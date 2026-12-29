#include "geai/window.hpp"

#include "geai/blueprint.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iterator>
#include <mutex>
#include <optional>
#include <thread>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <windowsx.h>
#endif

namespace geai::platform {

WindowSize first_window_size(WindowSize wanted, u32 dpi, WindowSize space) noexcept {
    if (wanted.width == 0u || wanted.height == 0u) {
        return {};
    }
    const auto half_steps = [](f64 scale) noexcept { return scale >= 1.0 ? std::floor(scale * 2.0) / 2.0 : scale; };
    const f64 fit = std::min(static_cast<f64>(space.width) / wanted.width, static_cast<f64>(space.height) / wanted.height);
    const f64 scale = std::min(half_steps(std::max(dpi / 96.0, 1.0)), half_steps(fit));
    return {static_cast<u32>(std::max(std::floor(wanted.width * scale + 1e-6), 1.0)),
            static_cast<u32>(std::max(std::floor(wanted.height * scale + 1e-6), 1.0))};
}

#if defined(_WIN32)

namespace {

constexpr wchar_t kClassName[] = L"GeaiGameWindow";

std::wstring to_wide(const std::string& utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int length = static_cast<int>(std::min<usize>(utf8.size(), 1u << 20u));
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), length, nullptr, 0);
    std::wstring wide(static_cast<usize>(std::max(n, 0)), L'\0');
    if (n > 0) {
        MultiByteToWideChar(CP_UTF8, 0, utf8.data(), length, wide.data(), n);
    }
    return wide;
}

Key special_key(WPARAM vk) noexcept {
    switch (vk) {
        case VK_RETURN: return Key::Enter;
        case VK_ESCAPE: return Key::Escape;
        case VK_BACK: return Key::Backspace;
        case VK_TAB: return Key::Tab;
        case VK_LEFT: return Key::Left;
        case VK_RIGHT: return Key::Right;
        case VK_UP: return Key::Up;
        case VK_DOWN: return Key::Down;
        case VK_F1: return Key::F1;
        case VK_F2: return Key::F2;
        case VK_F3: return Key::F3;
        case VK_F4: return Key::F4;
        case VK_F5: return Key::F5;
        case VK_F6: return Key::F6;
        case VK_F7: return Key::F7;
        case VK_F8: return Key::F8;
        case VK_F9: return Key::F9;
        case VK_F12: return Key::F12;
        case VK_HOME: return Key::Home;
        case VK_END: return Key::End;
        case VK_DELETE: return Key::Delete;
        default: return Key::None;
    }
}

std::mutex g_windows_mutex;
HWND g_open_windows[64]{};
usize g_open_window_count = 0u;

void register_window(HWND hwnd) noexcept {
    if (hwnd == nullptr) {
        return;
    }
    const std::lock_guard<std::mutex> lock(g_windows_mutex);
    for (usize i = 0u; i < g_open_window_count; ++i) {
        if (g_open_windows[i] == hwnd) {
            return;
        }
    }
    if (g_open_window_count < std::size(g_open_windows)) {
        g_open_windows[g_open_window_count++] = hwnd;
    }
}

void unregister_window(HWND hwnd) noexcept {
    if (hwnd == nullptr) {
        return;
    }
    const std::lock_guard<std::mutex> lock(g_windows_mutex);
    for (usize i = 0u; i < g_open_window_count; ++i) {
        if (g_open_windows[i] == hwnd) {
            for (usize j = i + 1u; j < g_open_window_count; ++j) {
                g_open_windows[j - 1u] = g_open_windows[j];
            }
            g_open_windows[--g_open_window_count] = nullptr;
            return;
        }
    }
}

bool is_right_key(LPARAM lp) noexcept {  // Right Ctrl, not the left one
    return (lp & (1 << 24)) != 0;
}

bool is_repeat(LPARAM lp) noexcept {
    return (lp & (1 << 30)) != 0;  // The key was already down
}

u64 system_clock_ms() noexcept {
    return GetTickCount64();
}

HCURSOR arrow_cursor() noexcept {
    // 32512 = IDI_APPLICATION and IDC_ARROW, whose macros are narrow strings without UNICODE.
    return LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
}

// Functions that older versions of Windows 10 do not have.
template <typename F>
F user32_function(const char* name) noexcept {
    const HMODULE library = GetModuleHandleW(L"user32.dll");
    return library != nullptr ? reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(library, name))) : nullptr;
}

// Without this Windows would draw the window at 96 dpi and stretch it, which blurs the picture.
void use_physical_pixels() noexcept {
    using SetContext = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    using SetThread = DPI_AWARENESS_CONTEXT(WINAPI*)(DPI_AWARENESS_CONTEXT);
    const auto set_process = user32_function<SetContext>("SetProcessDpiAwarenessContext");
    const auto set_thread = user32_function<SetThread>("SetThreadDpiAwarenessContext");
    if (set_process == nullptr || set_thread == nullptr) {
        SetProcessDPIAware();
        return;
    }
    // Fails if the program has made its choice already; then only this thread differs from it.
    if (set_process(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) == FALSE) {
        set_thread(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

u32 dpi_of(HWND window) noexcept {
    using GetDpi = UINT(WINAPI*)(HWND);
    if (const auto get_dpi = user32_function<GetDpi>("GetDpiForWindow")) {
        return get_dpi(window);
    }
    const HDC dc = GetDC(window);
    const int dpi = dc != nullptr ? GetDeviceCaps(dc, LOGPIXELSX) : 96;
    if (dc != nullptr) {
        ReleaseDC(window, dc);
    }
    return static_cast<u32>(std::max(dpi, 96));
}

// The program's icon: a little level with a player and a coin on a rounded tile.
HICON make_icon(int size) noexcept {
    struct Paint {
        int r, g, b;
    };
    const auto paint_at = [](f32 x, f32 y, Paint& paint) noexcept {
        constexpr f32 kRadius = 0.2f;
        const f32 dx = std::max({kRadius - x, x - (1.0f - kRadius), 0.0f});
        const f32 dy = std::max({kRadius - y, y - (1.0f - kRadius), 0.0f});
        if (dx * dx + dy * dy > kRadius * kRadius) {
            return false;
        }
        const f32 cx = x - 0.69f;
        const f32 cy = y - 0.33f;
        if (y > 0.74f) {
            paint = {74, 190, 110};
        } else if (x > 0.18f && x < 0.48f && y > 0.44f) {
            paint = {120, 200, 255};
        } else if (cx * cx + cy * cy < 0.15f * 0.15f) {
            paint = {255, 208, 70};
        } else {
            paint = {30, 36, 62};
        }
        return true;
    };

    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = size;
    info.bmiHeader.biHeight = -size;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    const HBITMAP color = CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
    const HBITMAP mask = CreateBitmap(size, size, 1, 1, nullptr);  // Not used with an alpha channel, but required
    HICON icon = nullptr;
    if (color != nullptr && bits != nullptr && mask != nullptr) {
        constexpr int kSamples = 4;  // Per axis, for smooth edges
        u32* out = static_cast<u32*>(bits);
        for (int i = 0; i < size * size; ++i) {
            Paint sum{0, 0, 0};
            int hits = 0;
            for (int k = 0; k < kSamples * kSamples; ++k) {
                Paint paint{};
                const f32 x = (static_cast<f32>(i % size) + (static_cast<f32>(k % kSamples) + 0.5f) / kSamples) / static_cast<f32>(size);
                const f32 y = (static_cast<f32>(i / size) + (static_cast<f32>(k / kSamples) + 0.5f) / kSamples) / static_cast<f32>(size);
                if (paint_at(x, y, paint)) {
                    sum = {sum.r + paint.r, sum.g + paint.g, sum.b + paint.b};
                    ++hits;
                }
            }
            const int n = std::max(hits, 1);
            out[i] = (static_cast<u32>(hits * 255 / (kSamples * kSamples)) << 24u) | (static_cast<u32>(sum.r / n) << 16u) |
                     (static_cast<u32>(sum.g / n) << 8u) | static_cast<u32>(sum.b / n);
        }
        ICONINFO icon_info{};
        icon_info.fIcon = TRUE;
        icon_info.hbmMask = mask;
        icon_info.hbmColor = color;
        icon = CreateIconIndirect(&icon_info);  // Copies both bitmaps
    }
    if (color != nullptr) {
        DeleteObject(color);
    }
    if (mask != nullptr) {
        DeleteObject(mask);
    }
    return icon;
}

}  // namespace

struct Window::Impl {
    HWND hwnd = nullptr;
    bool closed = false;
    std::function<void()> session_end;
    bool held[256]{};
    bool shared = false;            // Two people at one keyboard
    bool pressed[256]{};        // Went down since the last pump(), even if released again
    bool mouse_down = false;
    bool mouse_pressed = false;
    i32 wheel = 0;            // Parts of a step
    int mouse_px = 0;           // In client pixels
    int mouse_py = 0;
    wchar_t high_surrogate = 0;
    std::vector<WindowEvent> incoming;
    std::vector<WindowEvent> events;
    std::vector<u32> pixels;    // Last presented frame as 0x00RRGGBB
    u32 width = 0u;
    u32 height = 0u;

    bool focused = false;
    std::optional<Gamepad> gamepad{std::in_place};
    u16 gamepad_mask = 0u;
    bool start_held = false;
    u64 (*clock_ms)() = &system_clock_ms;

    bool fullscreen = false;
    bool restoring = false;         // On the way back from full screen
    bool ignore_enter = false;      // Still held down from Alt+Enter
    LONG_PTR style = 0;             // The next three describe the window before full screen
    WINDOWPLACEMENT placement{};
    RECT place{};

    u64 pointer_used_ms = 0u;
    bool pointer_hidden = false;

    HICON big_icon = nullptr;
    HICON small_icon = nullptr;
    HDC back_dc = nullptr;
    HBITMAP back_bmp = nullptr;
    HGDIOBJ back_prev = nullptr;
    int back_w = 0;
    int back_h = 0;

    ~Impl() {
        release_backbuffer();
    }

    void release_backbuffer() noexcept {
        if (back_dc != nullptr) {
            if (back_prev != nullptr) {
                SelectObject(back_dc, back_prev);
                back_prev = nullptr;
            }
            if (back_bmp != nullptr) {
                DeleteObject(back_bmp);
                back_bmp = nullptr;
            }
            DeleteDC(back_dc);
            back_dc = nullptr;
        }
        back_w = 0;
        back_h = 0;
    }

    void set_key_state(WPARAM wp, LPARAM lp, bool down) noexcept {
        const usize idx = wp & 0xFFu;
        if (wp == VK_CONTROL) {
            const usize side = is_right_key(lp) ? VK_RCONTROL : VK_LCONTROL;
            held[side] = down;
            if (down) {
                pressed[side] = true;
            }
            held[VK_CONTROL] = held[VK_LCONTROL] || held[VK_RCONTROL];
            if (down) {
                pressed[VK_CONTROL] = true;
            }
            return;
        }
        held[idx] = down;
        if (down) {
            pressed[idx] = true;
        }
        if (wp == VK_LCONTROL || wp == VK_RCONTROL) {
            held[VK_CONTROL] = held[VK_LCONTROL] || held[VK_RCONTROL];
            if (down) {
                pressed[VK_CONTROL] = true;
            }
        }
    }

    void use_pointer() noexcept {
        pointer_used_ms = clock_ms();
        if (pointer_hidden) {
            pointer_hidden = false;
            set_cursor(arrow_cursor());
        }
    }

    void set_cursor(HCURSOR cursor) const noexcept {
        POINT p{};
        if (GetCursorPos(&p) != FALSE && WindowFromPoint(p) == hwnd) {
            SetCursor(cursor);
        }
    }

    void move_pointer(LPARAM lp) noexcept {
        const int x = GET_X_LPARAM(lp);
        const int y = GET_Y_LPARAM(lp);
        if (x != mouse_px || y != mouse_py) {  // Windows also sends the message without any movement
            mouse_px = x;
            mouse_py = y;
            use_pointer();
        }
    }

    void hide_idle_pointer() noexcept {
        if (fullscreen && focused && !pointer_hidden && clock_ms() - pointer_used_ms >= kPointerIdleMs) {
            pointer_hidden = true;
            set_cursor(nullptr);
        }
    }

    void poll_gamepad() {
        gamepad_mask = 0u;
        if (!focused) {
            start_held = true;  // A press meant for another program does not count later
            return;
        }
        GamepadState state;
        if (!gamepad->poll(clock_ms(), state)) {
            return;
        }
        gamepad_mask = gamepad_buttons(state);
        const bool start = (state.buttons & PAD_START) != 0u;
        if (start && !start_held) {
            incoming.push_back(WindowEvent{Key::Escape, 0u, false});
        }
        start_held = start;
    }

    bool cover_monitor() const noexcept {
        MONITORINFO monitor{};
        monitor.cbSize = sizeof(monitor);
        if (GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &monitor) == FALSE) {
            return false;
        }
        const RECT& m = monitor.rcMonitor;
        const UINT quiet = IsWindowVisible(hwnd) != FALSE ? 0u : SWP_NOACTIVATE | SWP_NOZORDER;
        return SetWindowPos(hwnd, HWND_TOP, m.left, m.top, m.right - m.left, m.bottom - m.top,
                            SWP_NOOWNERZORDER | SWP_FRAMECHANGED | quiet) != FALSE;
    }

    void enter_fullscreen() noexcept {
        if (IsIconic(hwnd) != FALSE) {
            ShowWindow(hwnd, SW_RESTORE);
        }
        placement.length = sizeof(placement);
        if (GetWindowPlacement(hwnd, &placement) == FALSE || GetWindowRect(hwnd, &place) == FALSE) {
            return;
        }
        if (IsWindowVisible(hwnd) == FALSE) {
            placement.showCmd = SW_HIDE;
        }
        style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        fullscreen = true;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & ~static_cast<LONG_PTR>(WS_OVERLAPPEDWINDOW | WS_MAXIMIZE));
        if (!cover_monitor()) {
            leave_fullscreen();
        }
    }

    void leave_fullscreen() noexcept {
        fullscreen = false;
        restoring = true;
        // SetWindowPlacement() maximizes again on its own.
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & ~static_cast<LONG_PTR>(WS_MAXIMIZE));
        SetWindowPlacement(hwnd, &placement);
        UINT flags = SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED | SWP_NOACTIVATE;
        // The placement does not know about windows snapped to a side, the rectangle does. Its monitor
        // may be gone by now.
        if (placement.showCmd == SW_SHOWMAXIMIZED || MonitorFromRect(&place, MONITOR_DEFAULTTONULL) == nullptr) {
            flags |= SWP_NOMOVE | SWP_NOSIZE;
        }
        SetWindowPos(hwnd, nullptr, place.left, place.top, place.right - place.left, place.bottom - place.top, flags);
        restoring = false;
    }

    void set_fullscreen(bool on) noexcept {
        if (on != fullscreen) {
            on ? enter_fullscreen() : leave_fullscreen();
            use_pointer();
        }
    }

    // Where the frame lies in the client area.
    RECT target() const noexcept {
        RECT client{};
        GetClientRect(hwnd, &client);
        if (width == 0u || height == 0u || client.right <= 0 || client.bottom <= 0) {
            return RECT{0, 0, 0, 0};
        }
        const f64 scale = std::min(static_cast<f64>(client.right) / width, static_cast<f64>(client.bottom) / height);
        const LONG w = std::max(1L, static_cast<LONG>(std::floor(scale * width + 0.5)));
        const LONG h = std::max(1L, static_cast<LONG>(std::floor(scale * height + 0.5)));
        const LONG x = (client.right - w) / 2;
        const LONG y = (client.bottom - h) / 2;
        return RECT{x, y, x + w, y + h};
    }

    bool blit(HDC dc) noexcept {
        RECT client{};
        GetClientRect(hwnd, &client);
        const int cw = client.right;
        const int ch = client.bottom;
        const RECT t = target();
        auto paint_to = [&](HDC dst) noexcept {
            const HBRUSH black = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
            const RECT bars[4] = {{0, 0, cw, t.top},
                                  {0, t.bottom, cw, ch},
                                  {0, t.top, t.left, t.bottom},
                                  {t.right, t.top, cw, t.bottom}};
            for (const RECT& bar : bars) {
                if (bar.right > bar.left && bar.bottom > bar.top) {
                    FillRect(dst, &bar, black);
                }
            }
            if (pixels.empty() || t.right <= t.left) {
                return true;
            }
            BITMAPINFO info{};
            info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            info.bmiHeader.biWidth = static_cast<LONG>(width);
            info.bmiHeader.biHeight = -static_cast<LONG>(height);  // Negative: first row on top
            info.bmiHeader.biPlanes = 1;
            info.bmiHeader.biBitCount = 32;
            info.bmiHeader.biCompression = BI_RGB;
            SetStretchBltMode(dst, COLORONCOLOR);
            const int lines = StretchDIBits(dst, t.left, t.top, t.right - t.left, t.bottom - t.top, 0, 0,
                                            static_cast<int>(width), static_cast<int>(height), pixels.data(), &info,
                                            DIB_RGB_COLORS, SRCCOPY);
            return lines != 0;
        };
        if (cw > 0 && ch > 0) {
            if (back_dc == nullptr || back_w != cw || back_h != ch) {
                release_backbuffer();
                HDC mem = CreateCompatibleDC(dc);
                HBITMAP bmp = mem != nullptr ? CreateCompatibleBitmap(dc, cw, ch) : nullptr;
                if (mem != nullptr && bmp != nullptr) {
                    back_dc = mem;
                    back_bmp = bmp;
                    back_prev = SelectObject(mem, bmp);
                    back_w = cw;
                    back_h = ch;
                } else {
                    if (bmp != nullptr) {
                        DeleteObject(bmp);
                    }
                    if (mem != nullptr) {
                        DeleteDC(mem);
                    }
                }
            }
            if (back_dc != nullptr) {
                if (paint_to(back_dc) && BitBlt(dc, 0, 0, cw, ch, back_dc, 0, 0, SRCCOPY) != FALSE) {
                    return true;
                }
            }
        }
        return paint_to(dc);
    }

    void forget_presses() noexcept {
        std::fill(std::begin(pressed), std::end(pressed), false);
        mouse_pressed = false;
    }

    void release_input() noexcept {
        std::fill(std::begin(held), std::end(held), false);
        mouse_down = false;
        forget_presses();
    }

    void type(wchar_t unit, bool repeat) {
        u32 codepoint = unit;
        if (IS_HIGH_SURROGATE(unit)) {
            high_surrogate = unit;
            return;
        }
        if (IS_LOW_SURROGATE(unit)) {
            if (high_surrogate == 0) {
                return;
            }
            codepoint = 0x10000u + ((static_cast<u32>(high_surrogate) - 0xD800u) << 10u) +
                        (static_cast<u32>(unit) - 0xDC00u);
        }
        high_surrogate = 0;
        if (codepoint >= 32u && codepoint != 127u) {
            incoming.push_back(WindowEvent{Key::None, codepoint, false, repeat});
        }
    }

    LRESULT handle(UINT message, WPARAM wp, LPARAM lp) {
        switch (message) {
            case WM_CLOSE:
                closed = true;  // The owner decides when to destroy the window
                return 0;
            case WM_ENDSESSION:
                if (wp != FALSE) {
                    closed = true;
                    if (session_end) {
                        try {
                            session_end();
                        } catch (...) {  // Not through Windows; there is nobody left to tell
                        }
                    }
                }
                return 0;
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                const HDC dc = BeginPaint(hwnd, &ps);
                if (dc != nullptr) {
                    (void)blit(dc);
                }
                EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_PRINTCLIENT:  // Screenshots of hidden or covered windows
                (void)blit(reinterpret_cast<HDC>(wp));
                return 0;
            case WM_SETFOCUS:
                focused = true;
                use_pointer();
                return 0;
            case WM_KILLFOCUS:
                focused = false;
                gamepad_mask = 0u;
                incoming.push_back(WindowEvent{Key::FocusLost, 0u, false, false});
                release_input();
                use_pointer();
                return 0;
            case WM_SETCURSOR:
                if (pointer_hidden && LOWORD(lp) == HTCLIENT) {
                    SetCursor(nullptr);
                    return TRUE;
                }
                break;
            case WM_DPICHANGED:
                if (fullscreen) {
                    (void)cover_monitor();
                } else if (!restoring) {  // Windows suggests a rectangle of the same visible size
                    const RECT& r = *reinterpret_cast<const RECT*>(lp);
                    SetWindowPos(hwnd, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top,
                                 SWP_NOZORDER | SWP_NOACTIVATE);
                }
                return 0;
            case WM_DISPLAYCHANGE:  // Another resolution, or a monitor was unplugged
                if (fullscreen) {
                    (void)cover_monitor();
                }
                break;
            case WM_KEYDOWN: {
                if (wp == VK_F11) {
                    if (!is_repeat(lp)) {
                        set_fullscreen(!fullscreen);
                    }
                    return 0;
                }
                if (wp == VK_RETURN) {
                    ignore_enter = ignore_enter && is_repeat(lp);
                    if (ignore_enter) {
                        return 0;
                    }
                }
                set_key_state(wp, lp, true);
                const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
                const Key key = (ctrl && wp == 'V') ? Key::Paste : special_key(wp);
                if (key != Key::None) {
                    incoming.push_back(WindowEvent{key, 0u, ctrl, is_repeat(lp)});
                }
                return 0;
            }
            case WM_KEYUP:
                set_key_state(wp, lp, false);
                return 0;
            case WM_SYSKEYUP:  // Sent instead of WM_KEYUP while Alt is down
                set_key_state(wp, lp, false);
                break;
            case WM_SYSKEYDOWN:
                if (wp == VK_F4) {
                    closed = true;
                    return 0;
                }
                if (wp == VK_RETURN) {
                    if (!is_repeat(lp)) {
                        ignore_enter = true;
                        set_fullscreen(!fullscreen);
                    }
                    return 0;
                }
                // F10 comes here even without Alt because it opens the menu elsewhere.
                if (wp == VK_F10 && (lp & (1 << 29)) == 0) {
                    incoming.push_back(WindowEvent{Key::F10, 0u, (GetKeyState(VK_CONTROL) & 0x8000) != 0});
                    return 0;
                }
                set_key_state(wp, lp, true);
                break;
            case WM_SYSCHAR:
                if (wp == VK_RETURN) {
                    return 0;  // Windows would beep
                }
                break;
            case WM_SYSCOMMAND:
                if ((wp & 0xFFF0u) == SC_KEYMENU) {
                    return 0;  // A tap on Alt must not freeze the game in the window menu
                }
                break;
            case WM_CHAR:
                type(static_cast<wchar_t>(wp), is_repeat(lp));
                return 0;
            case WM_MOUSEMOVE:
                move_pointer(lp);
                return 0;
            case WM_LBUTTONDOWN:
                move_pointer(lp);
                use_pointer();
                mouse_down = true;
                mouse_pressed = true;
                SetCapture(hwnd);
                return 0;
            case WM_RBUTTONDOWN:
                move_pointer(lp);
                use_pointer();
                incoming.push_back(WindowEvent{Key::RightClick});
                return 0;
            case WM_MOUSEWHEEL: {
                // Fine wheels and touchpads send parts of a step.
                wheel += static_cast<i32>(static_cast<i16>(HIWORD(wp)));
                for (; wheel >= WHEEL_DELTA; wheel -= WHEEL_DELTA) {
                    incoming.push_back(WindowEvent{Key::WheelUp});
                }
                for (; wheel <= -WHEEL_DELTA; wheel += WHEEL_DELTA) {
                    incoming.push_back(WindowEvent{Key::WheelDown});
                }
                return 0;
            }
            case WM_LBUTTONUP:
                mouse_down = false;
                if (GetCapture() == hwnd) {
                    ReleaseCapture();
                }
                return 0;
            case WM_CAPTURECHANGED:
                mouse_down = false;
                return 0;
            default:
                break;
        }
        return DefWindowProcW(hwnd, message, wp, lp);
    }

    static LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wp, LPARAM lp) {
        if (message == WM_NCCREATE) {
            const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lp);
            auto* self = static_cast<Impl*>(create->lpCreateParams);
            self->hwnd = window;
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        auto* self = reinterpret_cast<Impl*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        return self != nullptr ? self->handle(message, wp, lp) : DefWindowProcW(window, message, wp, lp);
    }
};

Window::Window() : impl_(std::make_unique<Impl>()) {}
Window::~Window() {
    destroy();
}

bool Window::create(const std::string& title_utf8, u32 width, u32 height, bool visible) {
    if (impl_->hwnd != nullptr || width == 0u || height == 0u || width > 16384u || height > 16384u) {
        return false;
    }
    use_physical_pixels();
    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = &Impl::window_proc;
    wc.hInstance = instance;
    wc.hCursor = arrow_cursor();
    wc.lpszClassName = kClassName;
    if (RegisterClassExW(&wc) == 0 && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        return false;
    }

    impl_->closed = false;
    impl_->release_input();
    const std::wstring title = to_wide(title_utf8);
    const HWND hwnd = CreateWindowExW(0, kClassName, title.c_str(), WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                      static_cast<int>(width), static_cast<int>(height), nullptr, nullptr, instance,
                                      impl_.get());
    if (hwnd == nullptr) {
        impl_->hwnd = nullptr;
        return false;
    }
    register_window(hwnd);
    impl_->big_icon = make_icon(GetSystemMetrics(SM_CXICON));
    impl_->small_icon = make_icon(GetSystemMetrics(SM_CXSMICON));
    SendMessageW(hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(impl_->big_icon));
    SendMessageW(hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(impl_->small_icon));

    // Only now is the monitor known, and with it the size of the frame around the picture.
    RECT outer{};
    RECT inner{};
    GetWindowRect(hwnd, &outer);
    GetClientRect(hwnd, &inner);
    const LONG frame_width = outer.right - outer.left - inner.right;
    const LONG frame_height = outer.bottom - outer.top - inner.bottom;
    WindowSize size{width, height};
    POINT corner{outer.left, outer.top};
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    if (visible && GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &monitor) != FALSE) {
        const RECT& work = monitor.rcWork;
        size = first_window_size(size, dpi_of(hwnd),
                                 {static_cast<u32>(std::max(work.right - work.left - frame_width, 1L)),
                                  static_cast<u32>(std::max(work.bottom - work.top - frame_height, 1L))});
        corner.x = work.left + (work.right - work.left - frame_width - static_cast<LONG>(size.width)) / 2;
        corner.y = work.top + (work.bottom - work.top - frame_height - static_cast<LONG>(size.height)) / 2;
    }
    SetWindowPos(hwnd, nullptr, corner.x, corner.y, static_cast<int>(size.width) + frame_width,
                 static_cast<int>(size.height) + frame_height, SWP_NOZORDER | SWP_NOACTIVATE);
    if (visible) {
        ShowWindow(hwnd, SW_SHOWNORMAL);
        SetForegroundWindow(hwnd);
    }
    return true;
}

void Window::destroy() noexcept {
    if (impl_->hwnd != nullptr) {
        impl_->use_pointer();  // Brings it back if it is hidden
        unregister_window(impl_->hwnd);
        SetWindowLongPtrW(impl_->hwnd, GWLP_USERDATA, 0);
        DestroyWindow(impl_->hwnd);
        impl_->hwnd = nullptr;
    }
    impl_->release_backbuffer();
    for (HICON* icon : {&impl_->big_icon, &impl_->small_icon}) {
        if (*icon != nullptr) {
            DestroyIcon(*icon);
            *icon = nullptr;
        }
    }
    impl_->focused = false;
    impl_->fullscreen = false;
    impl_->gamepad_mask = 0u;
    impl_->incoming.clear();
    impl_->events.clear();
}

bool Window::is_open() const noexcept {
    return impl_->hwnd != nullptr && !impl_->closed;
}

void Window::set_title(const std::string& title_utf8) {
    if (impl_->hwnd != nullptr) {
        SetWindowTextW(impl_->hwnd, to_wide(title_utf8).c_str());
    }
}

bool Window::pump() {
    MSG msg{};
    impl_->forget_presses();
    while (impl_->hwnd != nullptr && PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE) != 0) {
        if (msg.message == WM_QUIT) {
            impl_->closed = true;
            break;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    impl_->poll_gamepad();
    impl_->hide_idle_pointer();
    impl_->events.clear();
    std::swap(impl_->events, impl_->incoming);
    return is_open();
}

const std::vector<WindowEvent>& Window::events() const noexcept {
    return impl_->events;
}

u16 Window::buttons() const noexcept {
    using namespace game;
    const auto held = [&](int vk) noexcept { return impl_->held[vk] || impl_->pressed[vk]; };
    u32 b = 0u;
    if (impl_->shared) {
        b |= held('A') ? BUTTON_LEFT : 0u;
        b |= held('D') ? BUTTON_RIGHT : 0u;
        b |= held('W') ? (BUTTON_UP | BUTTON_JUMP) : 0u;
        b |= held('S') ? BUTTON_DOWN : 0u;
        b |= held(VK_SPACE) ? BUTTON_JUMP : 0u;
        b |= held('F') ? BUTTON_FIRE : 0u;
        b |= held('E') ? BUTTON_ACTION : 0u;
        b |= (impl_->mouse_down || impl_->mouse_pressed) ? (BUTTON_MOUSE | BUTTON_FIRE) : 0u;
        return static_cast<u16>(b);
    }
    b |= (held(VK_LEFT) || held('A')) ? BUTTON_LEFT : 0u;
    b |= (held(VK_RIGHT) || held('D')) ? BUTTON_RIGHT : 0u;
    b |= (held(VK_UP) || held('W')) ? (BUTTON_UP | BUTTON_JUMP) : 0u;
    b |= (held(VK_DOWN) || held('S')) ? BUTTON_DOWN : 0u;
    b |= held(VK_SPACE) ? BUTTON_JUMP : 0u;
    b |= (held('X') || held('J') || held(VK_CONTROL)) ? BUTTON_FIRE : 0u;
    b |= (held('E') || held('C') || held(VK_RETURN)) ? BUTTON_ACTION : 0u;
    b |= (impl_->mouse_down || impl_->mouse_pressed) ? (BUTTON_MOUSE | BUTTON_FIRE) : 0u;
    return static_cast<u16>(b | impl_->gamepad_mask);
}

u16 Window::buttons2() const noexcept {
    using namespace game;
    if (!impl_->shared) {
        return 0u;
    }
    const auto held = [&](int vk) noexcept { return impl_->held[vk] || impl_->pressed[vk]; };
    u32 b = 0u;
    b |= held(VK_LEFT) ? BUTTON_LEFT : 0u;
    b |= held(VK_RIGHT) ? BUTTON_RIGHT : 0u;
    b |= held(VK_UP) ? (BUTTON_UP | BUTTON_JUMP) : 0u;
    b |= held(VK_DOWN) ? BUTTON_DOWN : 0u;
    b |= held(VK_RCONTROL) ? BUTTON_FIRE : 0u;
    b |= held(VK_RETURN) ? BUTTON_ACTION : 0u;
    return static_cast<u16>(b | impl_->gamepad_mask);
}

void Window::share_keyboard(bool shared) noexcept {
    impl_->shared = shared;
}

void Window::on_session_end(std::function<void()> callback) {
    impl_->session_end = std::move(callback);
}

bool Window::close_from_outside() noexcept {
    HWND target = nullptr;
    {
        const std::lock_guard<std::mutex> lock(g_windows_mutex);
        while (g_open_window_count > 0u) {
            const HWND candidate = g_open_windows[g_open_window_count - 1u];
            if (candidate != nullptr && IsWindow(candidate) != FALSE) {
                target = candidate;
                break;
            }
            g_open_windows[--g_open_window_count] = nullptr;
        }
    }
    return target != nullptr && PostMessageW(target, WM_CLOSE, 0, 0) != FALSE;
}

bool Window::set_fullscreen(bool fullscreen) {
    if (impl_->hwnd == nullptr) {
        return false;
    }
    impl_->set_fullscreen(fullscreen);
    return impl_->fullscreen == fullscreen;
}

bool Window::is_fullscreen() const noexcept {
    return impl_->fullscreen;
}

void Window::set_test_hooks(Gamepad::Reader gamepad, u64 (*clock_ms)()) noexcept {
    impl_->gamepad.emplace(gamepad);
    impl_->clock_ms = clock_ms != nullptr ? clock_ms : &system_clock_ms;
}

f32 Window::mouse_x() const noexcept {
    const RECT t = impl_->hwnd != nullptr ? impl_->target() : RECT{};
    return t.right > t.left ? static_cast<f32>(impl_->mouse_px - t.left) * static_cast<f32>(impl_->width) /
                                  static_cast<f32>(t.right - t.left)
                            : 0.0f;
}

f32 Window::mouse_y() const noexcept {
    const RECT t = impl_->hwnd != nullptr ? impl_->target() : RECT{};
    return t.bottom > t.top ? static_cast<f32>(impl_->mouse_py - t.top) * static_cast<f32>(impl_->height) /
                                  static_cast<f32>(t.bottom - t.top)
                            : 0.0f;
}

bool Window::present(const u8* rgb24, u32 width, u32 height) {
    if (impl_->hwnd == nullptr || rgb24 == nullptr || width == 0u || height == 0u || width > 16384u || height > 16384u) {
        return false;
    }
    const usize count = static_cast<usize>(width) * height;
    impl_->pixels.resize(count);
    impl_->width = width;
    impl_->height = height;
    u32* out = impl_->pixels.data();
    for (usize i = 0; i < count; ++i, rgb24 += 3) {
        out[i] = (static_cast<u32>(rgb24[0]) << 16u) | (static_cast<u32>(rgb24[1]) << 8u) | rgb24[2];
    }
    const HDC dc = GetDC(impl_->hwnd);
    if (dc == nullptr) {
        return false;
    }
    const bool ok = impl_->blit(dc);
    ReleaseDC(impl_->hwnd, dc);
    return ok;
}

std::string Window::clipboard_text() const {
    std::string text;
    if (impl_->hwnd == nullptr || OpenClipboard(impl_->hwnd) == 0) {
        return text;
    }
    struct ClipboardGuard {
        ~ClipboardGuard() { CloseClipboard(); }
    } clipboard_guard;
    if (const HANDLE handle = GetClipboardData(CF_UNICODETEXT)) {
        if (const auto* wide = static_cast<const wchar_t*>(GlobalLock(handle))) {
            struct UnlockGuard {
                HANDLE handle;
                ~UnlockGuard() { GlobalUnlock(handle); }
            } unlock_guard{handle};
            // The clipboard belongs to other programs: do not rely on the terminator.
            const usize capacity = GlobalSize(handle) / sizeof(wchar_t);
            usize length = 0u;
            while (length < capacity && length < 65536u && wide[length] != L'\0') {
                ++length;
            }
            const int n = length == 0u ? 0
                                       : WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(length), nullptr, 0,
                                                             nullptr, nullptr);
            if (n > 0) {
                text.resize(static_cast<usize>(n));
                WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(length), text.data(), n, nullptr, nullptr);
            }
        }
    }
    return text;
}

void* Window::native_handle() const noexcept {
    return impl_->hwnd;
}

// ============================================================================
// FramePacer
// ============================================================================

namespace {

i64 clock_now() noexcept {
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

}  // namespace

FramePacer::FramePacer(u32 ticks_per_second) {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    frequency_ = f.QuadPart;
    period_ = std::max<i64>(1, frequency_ / std::max(ticks_per_second, 1u));
#if defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
    timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
    if (timer_ == nullptr) {  // Before Windows 10 1803
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
    }
    reset();
}

FramePacer::~FramePacer() {
    if (timer_ != nullptr) {
        CloseHandle(timer_);
    }
}

void FramePacer::reset() noexcept {
    next_ = clock_now() + period_;
}

u32 FramePacer::wait() noexcept {
    i64 now = clock_now();
    while (now < next_) {
        const i64 hundred_ns = (next_ - now) * 10000000 / frequency_;
        LARGE_INTEGER due{};
        due.QuadPart = -std::max<i64>(hundred_ns, 1);  // Negative: relative
        if (timer_ != nullptr && SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE) != 0) {
            WaitForSingleObject(timer_, 100);
        } else {
            Sleep(1);
        }
        now = clock_now();
    }
    const i64 due_ticks = 1 + (now - next_) / period_;
    if (due_ticks > static_cast<i64>(kMaxCatchUp)) {
        next_ = now + period_;
        return 1u;
    }
    next_ += due_ticks * period_;
    return static_cast<u32>(due_ticks);
}

#else  // !_WIN32

struct Window::Impl {
    std::vector<WindowEvent> events;
};

Window::Window() : impl_(std::make_unique<Impl>()) {}
Window::~Window() = default;
bool Window::create(const std::string&, u32, u32, bool) { return false; }
void Window::destroy() noexcept {}
bool Window::is_open() const noexcept { return false; }
void Window::set_title(const std::string&) {}
bool Window::pump() { return false; }
const std::vector<WindowEvent>& Window::events() const noexcept { return impl_->events; }
u16 Window::buttons() const noexcept { return 0u; }
f32 Window::mouse_x() const noexcept { return 0.0f; }
f32 Window::mouse_y() const noexcept { return 0.0f; }
bool Window::present(const u8*, u32, u32) { return false; }
std::string Window::clipboard_text() const { return {}; }
void* Window::native_handle() const noexcept { return nullptr; }
bool Window::set_fullscreen(bool) { return false; }
bool Window::is_fullscreen() const noexcept { return false; }
u16 Window::buttons2() const noexcept { return 0u; }
void Window::share_keyboard(bool) noexcept {}
bool Window::close_from_outside() noexcept { return false; }
void Window::on_session_end(std::function<void()>) {}
void Window::set_test_hooks(Gamepad::Reader, u64 (*)()) noexcept {}

namespace {

i64 clock_now() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

FramePacer::FramePacer(u32 ticks_per_second)
    : period_(1000000000 / static_cast<i64>(std::max(ticks_per_second, 1u))), frequency_(1000000000) {
    reset();
}
FramePacer::~FramePacer() = default;
void FramePacer::reset() noexcept { next_ = clock_now() + period_; }
u32 FramePacer::wait() noexcept {
    i64 now = clock_now();
    if (now < next_) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(next_ - now));
        now = std::max(clock_now(), next_);
    }
    const i64 due_ticks = 1 + (now - next_) / period_;
    if (due_ticks > static_cast<i64>(kMaxCatchUp)) {
        next_ = now + period_;
        return 1u;
    }
    next_ += due_ticks * period_;
    return static_cast<u32>(due_ticks);
}

#endif

}  // namespace geai::platform
