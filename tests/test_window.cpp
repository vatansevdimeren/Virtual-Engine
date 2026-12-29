#include "geai/game_view.hpp"
#include "geai/window.hpp"
#include "test_support.hpp"

#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#if defined(_WIN32)
    #include <windows.h>
#endif

using namespace geai;
using namespace geai::platform;

namespace {

void test_view(const char* ppm_path) {
    game::Blueprint bp;
    game::Diagnostics d;
    CHECK(game::load_blueprint(game::blueprint_example(), bp, d));
    game::GameRuntime g;
    observer::SoftwareRenderer canvas;
    CHECK(!game::draw_game(canvas, g, 640u, 360u));
    CHECK(g.init(bp));
    for (u32 i = 0; i < 40u; ++i) {
        (void)g.tick({game::BUTTON_RIGHT, {}});
    }
    CHECK(!game::draw_game(canvas, g, 0u, 360u));
    CHECK(game::draw_game(canvas, g, 640u, 360u));
    CHECK(canvas.width() == 640u && canvas.height() == 360u);
    const std::vector<u8> first(canvas.data(), canvas.data() + canvas.byte_size());
    CHECK(game::draw_game(canvas, g, 640u, 360u));
    CHECK(std::vector<u8>(canvas.data(), canvas.data() + canvas.byte_size()) == first);
    if (ppm_path != nullptr) {
        CHECK(canvas.write_ppm(ppm_path));
    }

    const game::Camera camera = game::compute_camera(g, 640u, 360u);
    const Vec2 p = camera.to_world(100.0f, 50.0f);
    const Vec2 q = camera.to_screen(p);
    CHECK(std::fabs(q.x - 100.0f) < 0.01f && std::fabs(q.y - 50.0f) < 0.01f);
    CHECK(camera.to_screen({0.0f, 0.0f}).x < 0.5f);  // The left edge of the level is at or beyond the frame's
    for (const u32 size : {1u, 7u, 64u}) {
        CHECK(game::draw_game(canvas, g, size, size));
    }
}

#if defined(_WIN32)
void test_window() {
    Window window;
    CHECK(!window.is_open() && window.buttons() == 0u && !window.pump());
    if (!window.create("Pencere \xC4\x9F\xC3\xBC\xC5\x9F", 640u, 360u, false)) {
        std::printf("no window station here, skipping the window test\n");
        return;
    }
    const HWND hwnd = static_cast<HWND>(window.native_handle());
    CHECK(window.is_open() && !window.create("again", 10u, 10u, false));

    // The frame arrives in the window: 4x2 pixels scaled to 640x320 with black bars.
    const u8 frame[4 * 2 * 3] = {255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255,
                                 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30};
    CHECK(window.present(frame, 4u, 2u));
    CHECK(!window.present(nullptr, 4u, 2u));
    const HDC dc = GetDC(hwnd);
    const HDC memory = CreateCompatibleDC(dc);
    const HBITMAP bitmap = CreateCompatibleBitmap(dc, 640, 360);
    const HGDIOBJ previous = SelectObject(memory, bitmap);
    SendMessageW(hwnd, WM_PRINTCLIENT, reinterpret_cast<WPARAM>(memory), PRF_CLIENT);
    CHECK(GetPixel(memory, 80, 100) == RGB(255, 0, 0));
    CHECK(GetPixel(memory, 240, 100) == RGB(0, 255, 0));
    CHECK(GetPixel(memory, 560, 300) == RGB(10, 20, 30));
    CHECK(GetPixel(memory, 300, 5) == RGB(0, 0, 0));
    SelectObject(memory, previous);
    DeleteObject(bitmap);
    DeleteDC(memory);
    ReleaseDC(hwnd, dc);

    // Input.
    PostMessageW(hwnd, WM_KEYDOWN, VK_RIGHT, 1);
    PostMessageW(hwnd, WM_KEYDOWN, VK_SPACE, 1);
    PostMessageW(hwnd, WM_CHAR, 0x011F, 1);
    PostMessageW(hwnd, WM_CHAR, 0xD83D, 1);
    PostMessageW(hwnd, WM_CHAR, 0xDE00, 1);
    PostMessageW(hwnd, WM_CHAR, 0xDE00, 1);
    PostMessageW(hwnd, WM_MOUSEMOVE, 0, MAKELPARAM(320, 180));
    CHECK(window.pump());
    CHECK(window.buttons() == (game::BUTTON_RIGHT | game::BUTTON_JUMP));
    std::vector<u32> typed;
    bool right = false;
    for (const WindowEvent& e : window.events()) {
        if (e.codepoint != 0u && e.codepoint != ' ') {
            typed.push_back(e.codepoint);
        }
        right = right || e.key == Key::Right;
    }
    CHECK(right && typed == (std::vector<u32>{0x11Fu, 0x1F600u}));
    CHECK(std::fabs(window.mouse_x() - 2.0f) < 0.01f && std::fabs(window.mouse_y() - 1.0f) < 0.01f);
    CHECK(window.pump() && window.events().empty());
    PostMessageW(hwnd, WM_KEYUP, VK_SPACE, 1);
    CHECK(window.pump() && window.buttons() == game::BUTTON_RIGHT);
    SendMessageW(hwnd, WM_KILLFOCUS, 0, 0);
    CHECK(window.buttons() == 0u);

    // Released while Alt is down.
    PostMessageW(hwnd, WM_KEYDOWN, 'D', 1);
    CHECK(window.pump() && window.buttons() == game::BUTTON_RIGHT);
    PostMessageW(hwnd, WM_SYSKEYUP, 'D', 1);
    CHECK(window.pump() && window.buttons() == 0u);
    window.share_keyboard(true);
    PostMessageW(hwnd, WM_KEYDOWN, VK_CONTROL, 1);
    PostMessageW(hwnd, WM_KEYDOWN, VK_CONTROL, 1 | 1 << 24);
    CHECK(window.pump() && window.buttons2() == game::BUTTON_FIRE);
    PostMessageW(hwnd, WM_SYSKEYUP, VK_CONTROL, 1 | 1 << 24);
    CHECK(window.pump() && window.buttons2() == 0u);
    window.share_keyboard(false);
    // Left Ctrl is still held after Right Ctrl release -> fire remains down.
    CHECK(window.buttons() == game::BUTTON_FIRE);
    PostMessageW(hwnd, WM_KEYUP, VK_CONTROL, 1);
    CHECK(window.pump() && window.buttons() == 0u);

    // Every key of the game, alone and with two people at the keyboard.
    struct Case {
        WPARAM key;
        LPARAM lp;
        u32 alone;
        u32 first;
        u32 second;
    };
    using namespace game;
    constexpr LPARAM kRight = 1 | 1 << 24;
    constexpr u32 kUp = BUTTON_UP | BUTTON_JUMP;
    for (const Case& c : {Case{'W', 1, kUp, kUp, 0u}, Case{'A', 1, BUTTON_LEFT, BUTTON_LEFT, 0u},
                          Case{'S', 1, BUTTON_DOWN, BUTTON_DOWN, 0u}, Case{VK_UP, 1, kUp, 0u, kUp},
                          Case{VK_LEFT, 1, BUTTON_LEFT, 0u, BUTTON_LEFT}, Case{VK_DOWN, 1, BUTTON_DOWN, 0u, BUTTON_DOWN},
                          Case{VK_SPACE, 1, BUTTON_JUMP, BUTTON_JUMP, 0u}, Case{'X', 1, BUTTON_FIRE, 0u, 0u},
                          Case{'J', 1, BUTTON_FIRE, 0u, 0u}, Case{'F', 1, 0u, BUTTON_FIRE, 0u},
                          Case{VK_CONTROL, 1, BUTTON_FIRE, 0u, 0u}, Case{VK_CONTROL, kRight, BUTTON_FIRE, 0u, BUTTON_FIRE},
                          Case{'E', 1, BUTTON_ACTION, BUTTON_ACTION, 0u}, Case{'C', 1, BUTTON_ACTION, 0u, 0u},
                          Case{VK_RETURN, 1, BUTTON_ACTION, 0u, BUTTON_ACTION}}) {
        PostMessageW(hwnd, WM_KEYDOWN, c.key, c.lp);
        CHECK(window.pump() && window.buttons() == c.alone && window.buttons2() == 0u);
        window.share_keyboard(true);
        CHECK(window.buttons() == c.first && window.buttons2() == c.second);
        PostMessageW(hwnd, WM_KEYUP, c.key, c.lp);
        CHECK(window.pump() && window.buttons() == 0u && window.buttons2() == 0u);
        window.share_keyboard(false);
    }

    // Holding a key is told apart from pressing it, and so is losing the focus.
    PostMessageW(hwnd, WM_KEYDOWN, VK_F1, 1);
    PostMessageW(hwnd, WM_KEYDOWN, VK_F1, 1 | 1 << 30);
    CHECK(window.pump() && window.events().size() == 2u && !window.events()[0].repeat && window.events()[1].repeat);
    SendMessageW(hwnd, WM_KILLFOCUS, 0, 0);
    CHECK(window.pump() && window.events().size() == 1u && window.events()[0].key == Key::FocusLost);
    PostMessageW(hwnd, WM_KEYUP, VK_F1, 1);
    CHECK(window.pump());

    // A press shorter than a frame counts for one frame.
    PostMessageW(hwnd, WM_KEYDOWN, VK_SPACE, 1);
    PostMessageW(hwnd, WM_KEYUP, VK_SPACE, 1);
    PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(320, 180));
    PostMessageW(hwnd, WM_LBUTTONUP, 0, MAKELPARAM(320, 180));
    CHECK(window.pump() && window.buttons() == (game::BUTTON_JUMP | game::BUTTON_MOUSE | game::BUTTON_FIRE));
    CHECK(window.pump() && window.buttons() == 0u);

    // The wheel counts whole steps, also when they arrive in parts.
    const auto roll = [&](int delta) { PostMessageW(hwnd, WM_MOUSEWHEEL, MAKEWPARAM(0, static_cast<WORD>(static_cast<short>(delta))), 0); };
    roll(WHEEL_DELTA / 2);
    CHECK(window.pump() && window.events().empty());
    roll(WHEEL_DELTA / 2);
    roll(-2 * WHEEL_DELTA);
    PostMessageW(hwnd, WM_RBUTTONDOWN, MK_RBUTTON, MAKELPARAM(320, 180));
    PostMessageW(hwnd, WM_RBUTTONUP, 0, MAKELPARAM(320, 180));
    CHECK(window.pump() && window.events().size() == 4u);
    if (window.events().size() == 4u) {
        CHECK(window.events()[0].key == Key::WheelUp && window.events()[1].key == Key::WheelDown);
        CHECK(window.events()[2].key == Key::WheelDown && window.events()[3].key == Key::RightClick);
    }
    CHECK(window.buttons() == 0u);

    // The end of the session: everything is saved before the message returns, and only if it really ends.
    u32 session_ends = 0u;
    window.on_session_end([&] { ++session_ends; });
    CHECK(SendMessageW(hwnd, WM_QUERYENDSESSION, 0, 0) != 0);
    (void)SendMessageW(hwnd, WM_ENDSESSION, FALSE, 0);
    CHECK(session_ends == 0u && window.is_open());
    window.set_title("x");
    CHECK(Window::close_from_outside());
    CHECK(!window.pump() && !window.is_open());
    window.destroy();
    CHECK(!Window::close_from_outside());
    CHECK(IsWindow(hwnd) == 0);
    CHECK(window.create("second", 100u, 100u, false) && window.pump());

    {
        Window ending;
        CHECK(ending.create("ending", 100u, 100u, false));
        ending.on_session_end([&] {
            ++session_ends;
            throw 1;
        });
        (void)SendMessageW(static_cast<HWND>(ending.native_handle()), WM_ENDSESSION, TRUE, 0);
        CHECK(session_ends == 1u && !ending.is_open());
    }

    // Nor may the icons of closed windows.
    const DWORD gdi_before = GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS);
    const DWORD user_before = GetGuiResources(GetCurrentProcess(), GR_USEROBJECTS);
    for (u32 i = 0; i < 20u; ++i) {
        Window other;
        CHECK(other.create("other", 100u, 100u, false));
        CHECK(SendMessageW(static_cast<HWND>(other.native_handle()), WM_GETICON, ICON_BIG, 0) != 0);
        CHECK(SendMessageW(static_cast<HWND>(other.native_handle()), WM_GETICON, ICON_SMALL, 0) != 0);
    }
    CHECK(GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS) <= gdi_before + 2u);
    CHECK(GetGuiResources(GetCurrentProcess(), GR_USEROBJECTS) <= user_before + 2u);

    // No GDI or user objects may pile up while presenting.
    const DWORD gdi = GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS);
    for (u32 i = 0; i < 500u; ++i) {
        (void)window.present(frame, 4u, 2u);
    }
    CHECK(GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS) <= gdi + 2u);
}

constexpr LPARAM kRepeat = 1 | (1 << 30);
constexpr LPARAM kAlt = 1 | (1 << 29);

u64 g_clock = 100000u;
u64 fake_clock() {
    return g_clock;
}

GamepadState g_pad;
bool read_fake_pad(u32 slot, GamepadState& out) {
    out = g_pad;
    return slot == 0u;
}

bool same(const RECT& a, const RECT& b) {
    return EqualRect(&a, &b) != 0;
}

RECT rect_of(HWND hwnd) {
    RECT r{};
    GetWindowRect(hwnd, &r);
    return r;
}

RECT monitor_of(HWND hwnd) {
    MONITORINFO info{};
    info.cbSize = sizeof(info);
    GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &info);
    return info.rcMonitor;
}

void test_fullscreen() {
    Window window;
    CHECK(!window.set_fullscreen(true) && !window.is_fullscreen());
    if (!window.create("fullscreen", 640u, 360u, false)) {
        return;
    }
    const HWND hwnd = static_cast<HWND>(window.native_handle());
    RECT client{};
    GetClientRect(hwnd, &client);
    CHECK(client.right == 640 && client.bottom == 360);

    // Real pixels: no stretching by Windows.
    using GetContext = DPI_AWARENESS_CONTEXT(WINAPI*)(HWND);
    using Equal = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT, DPI_AWARENESS_CONTEXT);
    const HMODULE user32 = GetModuleHandleW(L"user32.dll");
    const auto get_context = reinterpret_cast<GetContext>(reinterpret_cast<void*>(GetProcAddress(user32, "GetWindowDpiAwarenessContext")));
    const auto equal = reinterpret_cast<Equal>(reinterpret_cast<void*>(GetProcAddress(user32, "AreDpiAwarenessContextsEqual")));
    if (get_context != nullptr && equal != nullptr) {
        CHECK(equal(get_context(hwnd), DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) != 0);
    }

    // There and back to the same place. Holding the key does nothing more, and nobody hears of it.
    SetWindowPos(hwnd, nullptr, 37, 41, 700, 500, SWP_NOZORDER | SWP_NOACTIVATE);
    const RECT before = rect_of(hwnd);
    const LONG_PTR style = GetWindowLongPtrW(hwnd, GWL_STYLE);
    PostMessageW(hwnd, WM_KEYDOWN, VK_F11, 1);
    for (u32 i = 0; i < 3u; ++i) {  // With the first one an even number: toggling each time would show
        PostMessageW(hwnd, WM_KEYDOWN, VK_F11, kRepeat);
    }
    CHECK(window.pump() && window.events().empty() && window.buttons() == 0u);
    CHECK(window.is_fullscreen() && same(rect_of(hwnd), monitor_of(hwnd)));
    GetClientRect(hwnd, &client);
    CHECK(client.right == monitor_of(hwnd).right - monitor_of(hwnd).left);  // No frame
    CHECK(IsWindowVisible(hwnd) == 0);
    PostMessageW(hwnd, WM_KEYUP, VK_F11, 1);
    PostMessageW(hwnd, WM_KEYDOWN, VK_F11, 1);
    CHECK(window.pump() && window.events().empty() && !window.is_fullscreen());
    CHECK(same(rect_of(hwnd), before) && GetWindowLongPtrW(hwnd, GWL_STYLE) == style && IsWindowVisible(hwnd) == 0);

    // Alt+Enter, held until after Alt is released: neither an event nor the action button.
    PostMessageW(hwnd, WM_SYSKEYDOWN, VK_RETURN, kAlt);
    PostMessageW(hwnd, WM_SYSKEYDOWN, VK_RETURN, kAlt | kRepeat);
    PostMessageW(hwnd, WM_KEYDOWN, VK_RETURN, kRepeat);
    CHECK(window.pump() && window.events().empty() && window.buttons() == 0u && window.is_fullscreen());
    PostMessageW(hwnd, WM_KEYUP, VK_RETURN, 1);
    PostMessageW(hwnd, WM_KEYDOWN, VK_RETURN, 1);
    CHECK(window.pump() && window.buttons() == game::BUTTON_ACTION);
    CHECK(window.events().size() == 1u && window.events()[0].key == Key::Enter);
    PostMessageW(hwnd, WM_KEYUP, VK_RETURN, 1);
    CHECK(window.set_fullscreen(true) && window.set_fullscreen(false) && window.set_fullscreen(false));
    CHECK(same(rect_of(hwnd), before));

    // The other new keys.
    for (const WPARAM vk : {VK_F6, VK_F7, VK_F8, VK_F12, VK_HOME, VK_END, VK_DELETE}) {
        PostMessageW(hwnd, WM_KEYDOWN, vk, 1);
    }
    PostMessageW(hwnd, WM_SYSKEYDOWN, VK_F10, 1);
    CHECK(window.pump());
    std::vector<Key> keys;
    for (const WindowEvent& e : window.events()) {
        if (e.key != Key::None) {
            keys.push_back(e.key);
        }
    }
    CHECK(keys == (std::vector<Key>{Key::F6, Key::F7, Key::F8, Key::F12, Key::Home, Key::End, Key::Delete, Key::F10}));

    // From maximized and back. Maximizing shows the window, so make it transparent for the user.
    SetWindowLongPtrW(hwnd, GWL_EXSTYLE, GetWindowLongPtrW(hwnd, GWL_EXSTYLE) | WS_EX_LAYERED | WS_EX_TRANSPARENT);
    SetLayeredWindowAttributes(hwnd, 0, 0, LWA_ALPHA);
    ShowWindow(hwnd, SW_SHOWMAXIMIZED);
    CHECK(window.pump() && IsZoomed(hwnd) != 0);
    const RECT maximized = rect_of(hwnd);
    CHECK(window.set_fullscreen(true) && same(rect_of(hwnd), monitor_of(hwnd)));
    CHECK(window.pump() && window.is_fullscreen());
    CHECK(window.set_fullscreen(false) && IsZoomed(hwnd) != 0 && same(rect_of(hwnd), maximized));
    CHECK(window.pump());
    ShowWindow(hwnd, SW_RESTORE);
    CHECK(window.pump() && IsZoomed(hwnd) == 0 && same(rect_of(hwnd), before));
    CHECK(window.set_fullscreen(true));  // Closing in full screen is fine too
    window.destroy();
    CHECK(!window.is_fullscreen() && window.create("again", 64u, 64u, false) && !window.is_fullscreen());
}

void test_pointer() {
    Window window;
    window.set_test_hooks(&read_fake_pad, &fake_clock);
    if (!window.create("pointer", 640u, 360u, false)) {
        return;
    }
    const HWND hwnd = static_cast<HWND>(window.native_handle());
    const auto hidden = [hwnd] {
        SetCursor(LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)));
        SendMessageW(hwnd, WM_SETCURSOR, reinterpret_cast<WPARAM>(hwnd), MAKELPARAM(HTCLIENT, WM_MOUSEMOVE));
        return GetCursor() == nullptr;
    };
    const auto wait = [&window](u64 ms) {
        g_clock += ms;
        return window.pump();
    };
    SendMessageW(hwnd, WM_SETFOCUS, 0, 0);
    CHECK(wait(10000u) && !hidden());  // Not in a normal window
    CHECK(window.set_fullscreen(true));
    CHECK(wait(2900u) && !hidden());
    CHECK(wait(200u) && hidden());
    PostMessageW(hwnd, WM_MOUSEMOVE, 0, MAKELPARAM(0, 0));  // Where it was already
    CHECK(wait(16u) && hidden());
    PostMessageW(hwnd, WM_MOUSEMOVE, 0, MAKELPARAM(5, 5));
    CHECK(wait(16u) && !hidden());
    CHECK(wait(2900u) && !hidden() && wait(200u) && hidden());
    CHECK(window.set_fullscreen(false) && !hidden());
    CHECK(window.set_fullscreen(true) && wait(3000u) && hidden());
    SendMessageW(hwnd, WM_KILLFOCUS, 0, 0);
    CHECK(!hidden() && wait(5000u) && !hidden());
}

void test_gamepad_input() {
    Window window;
    window.set_test_hooks(&read_fake_pad, &fake_clock);
    if (!window.create("gamepad", 64u, 64u, false)) {
        return;
    }
    const HWND hwnd = static_cast<HWND>(window.native_handle());
    const auto frame = [&window] {
        g_clock += 16u;
        return window.pump();
    };
    g_pad = GamepadState{};
    g_pad.buttons = PAD_A | PAD_START;
    CHECK(frame() && window.buttons() == 0u && window.events().empty());  // No focus

    // Start was already down when the focus came: that press belongs to somebody else.
    SendMessageW(hwnd, WM_SETFOCUS, 0, 0);
    CHECK(frame() && window.buttons() == game::BUTTON_JUMP && window.events().empty());
    g_pad.buttons = 0u;
    CHECK(frame() && window.buttons() == 0u);
    g_pad.buttons = PAD_START;
    CHECK(frame() && window.events().size() == 1u && window.events()[0].key == Key::Escape);
    CHECK(frame() && window.events().empty());
    g_pad.buttons = PAD_X;
    PostMessageW(hwnd, WM_KEYDOWN, VK_LEFT, 1);
    CHECK(frame() && window.buttons() == (game::BUTTON_FIRE | game::BUTTON_LEFT));
    SendMessageW(hwnd, WM_KILLFOCUS, 0, 0);
    CHECK(window.buttons() == 0u && frame() && window.buttons() == 0u);
}
#endif

void test_pacer() {
    FramePacer pacer(60u);
    const auto start = std::chrono::steady_clock::now();
    u32 ticks = 0u;
    while (ticks < 60u) {
        const u32 due = pacer.wait();
        CHECK(due >= 1u && due <= FramePacer::kMaxCatchUp);
        ticks += due;
    }
    const f64 seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - start).count();
    std::printf("60 ticks took %.3f s\n", seconds);
    CHECK(seconds > 0.95);  // A busy machine may be late, never early
}

}  // namespace

int main(int argc, char** argv) {
    test_view(argc > 1 ? argv[1] : nullptr);
#if defined(_WIN32)
    test_window();
    test_fullscreen();
    test_pointer();
    test_gamepad_input();
#endif
    test_pacer();
    return test::finish("test_window");
}
