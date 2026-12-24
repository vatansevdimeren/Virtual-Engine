#pragma once

#include "geai/types.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace geai::platform {

// ============================================================================
// Gamepad (XInput, loaded at run time; without it, and on other systems, no pad is ever found)
// ============================================================================

enum GamepadButton : u16 {  // The values of XInput
    PAD_UP = 0x0001,
    PAD_DOWN = 0x0002,
    PAD_LEFT = 0x0004,
    PAD_RIGHT = 0x0008,
    PAD_START = 0x0010,
    PAD_A = 0x1000,
    PAD_B = 0x2000,
    PAD_X = 0x4000,
    PAD_Y = 0x8000,
};

struct GamepadState {
    u16 buttons = 0u;        // GamepadButton mask
    u8 right_trigger = 0u;   // 0 to 255
    i16 left_x = 0;          // Left stick, right and up are positive
    i16 left_y = 0;
};

// game::Button mask: left stick (8 directions) or d-pad to move, A or d-pad up to jump, X or the
// right trigger to fire, B or Y for the action. Start is not a button of the game.
u16 gamepad_buttons(const GamepadState& state) noexcept;

// Follows the first connected pad. Looking for one is slow, so each place is tried once per second.
class Gamepad {
public:
    // Reads the pad in one of the kSlots places; false = there is none. Tests bring their own.
    using Reader = bool (*)(u32 slot, GamepadState& out);

    explicit Gamepad(Reader reader = nullptr) noexcept;
    ~Gamepad();
    Gamepad(const Gamepad&) = delete;
    Gamepad& operator=(const Gamepad&) = delete;

    // Returns false, and a state with nothing pressed, if there is no pad.
    bool poll(u64 now_ms, GamepadState& out) noexcept;

    static constexpr u32 kSlots = 4u;
    static constexpr u64 kSearchMs = 250u;  // Between two places

private:
    void load() noexcept;
    bool read(u32 slot, GamepadState& out) const noexcept;

    Reader reader_ = nullptr;
    void* library_ = nullptr;
    void* get_state_ = nullptr;
    bool loaded_ = false;
    bool searched_ = false;
    u32 slot_ = kSlots;       // kSlots = none
    u32 next_slot_ = 0u;
    u64 next_search_ = 0u;
};

// ============================================================================
// Native window (Win32 + GDI, no other dependencies)
//
// Shows an RGB24 framebuffer and collects keyboard, mouse and gamepad input. All calls must come from
// the thread that called create(). On other systems create() fails and everything else does nothing.
//
// F11 and Alt+Enter switch between window and full screen; they are not passed on as events.
// ============================================================================

enum class Key : u8 {
    None, Enter, Escape, Backspace, Tab, Left, Right, Up, Down, Paste, F1, F2, F3, F4, F5, F9,
    F6, F7, F8, F10, F12, Home, End, Delete,
    // Not keys, but they arrive the same way:
    FocusLost,               // Another window is in front now
    RightClick,
    WheelUp, WheelDown       // One step of the mouse wheel
};

struct WindowEvent {
    Key key = Key::None;     // Set for special keys, including auto-repeat
    u32 codepoint = 0u;      // Set for typed characters (already translated by the keyboard layout)
    bool ctrl = false;
    bool repeat = false;     // Comes from holding the key down
};

struct WindowSize {
    u32 width = 0u;
    u32 height = 0u;
};

// The first size of a visible window: larger on a high-resolution monitor (96 dpi = 100 %), but only
// in steps of one half so that pixel graphics stay sharp, and never larger than the space there is.
WindowSize first_window_size(WindowSize wanted, u32 dpi, WindowSize space) noexcept;

class Window {
public:
    Window();
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    // The size is that of the picture area. An invisible window works like a visible one and gets
    // exactly this size; a visible one is adapted to the monitor with first_window_size().
    bool create(const std::string& title_utf8, u32 width, u32 height, bool visible = true);
    void destroy() noexcept;
    bool is_open() const noexcept;

    void set_title(const std::string& title_utf8);

    // Full screen covers the monitor the window is on. Leaving it brings the window back to the same
    // place, maximized if it was. The mouse pointer disappears there after kPointerIdleMs without
    // use. Returns whether the window is now in the state asked for.
    bool set_fullscreen(bool fullscreen);
    bool is_fullscreen() const noexcept;
    static constexpr u64 kPointerIdleMs = 3000u;

    // Handles pending window messages, reads the gamepad (only while the window has the focus) and
    // replaces events(). Returns false once the user has closed the window.
    bool pump();
    const std::vector<WindowEvent>& events() const noexcept;

    // game::Button mask of the keys held down: arrows or WASD to move, Space/Up/W to jump, X, J,
    // Ctrl or the left mouse button to fire, E, C or Enter for the action. The gamepad adds its own,
    // see gamepad_buttons(); its Start button is the event Key::Escape.
    u16 buttons() const noexcept;

    // Two people at one keyboard: buttons() becomes WASD, Space, F, E and the mouse; buttons2() the
    // arrows, right Ctrl to fire, Enter for the action, and the gamepad. Otherwise buttons2() is 0.
    void share_keyboard(bool shared) noexcept;
    u16 buttons2() const noexcept;

    // Asks the window that was opened last to close, as if the user had done it. From any thread;
    // false if there is none.
    static bool close_from_outside() noexcept;

    // Called when the user logs off or the computer shuts down: Windows may end the program as soon
    // as it returns, so whatever must not get lost has to be written there. The window then closes.
    void on_session_end(std::function<void()> callback);

    // Pointer position in pixels of the last presented frame.
    f32 mouse_x() const noexcept;
    f32 mouse_y() const noexcept;

    // Scales the frame to the window, keeping its proportions.
    bool present(const u8* rgb24, u32 width, u32 height);

    std::string clipboard_text() const;

    // The native handle (HWND), for tests.
    void* native_handle() const noexcept;

    // Replaces the gamepad and the clock (milliseconds), for tests. Null = the real one.
    void set_test_hooks(Gamepad::Reader gamepad, u64 (*clock_ms)()) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Keeps a loop at a fixed rate without drifting.
class FramePacer {
public:
    explicit FramePacer(u32 ticks_per_second = 60u);
    ~FramePacer();
    FramePacer(const FramePacer&) = delete;
    FramePacer& operator=(const FramePacer&) = delete;

    // Sleeps until the next tick is due and returns how many ticks to run: usually 1, more after a
    // short delay. After a long one (window dragged, computer asleep) the lost time is skipped.
    u32 wait() noexcept;
    void reset() noexcept;

    static constexpr u32 kMaxCatchUp = 4u;

private:
    void* timer_ = nullptr;
    i64 period_ = 0;    // In clock units
    i64 frequency_ = 1;
    i64 next_ = 0;
};

}  // namespace geai::platform
