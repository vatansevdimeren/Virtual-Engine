#include "geai/window.hpp"

#include "geai/blueprint.hpp"

#include <cstdlib>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    // Types only: the library is loaded at run time
    #include <xinput.h>
#endif

namespace geai::platform {

u16 gamepad_buttons(const GamepadState& state) noexcept {
    using namespace game;
    constexpr i64 kDeadZone = 11000;   // Of 32767: a worn stick rests well inside
    constexpr u8 kTrigger = 60u;       // Of 255
    const auto held = [&](u32 mask) noexcept { return (state.buttons & mask) != 0u; };

    u32 b = 0u;
    const i64 x = state.left_x;
    const i64 y = state.left_y;
    if (x * x + y * y >= kDeadZone * kDeadZone) {
        // Eight equal sectors: an axis counts from 22.5 degrees on, tan(22.5) = 0.4142.
        const i64 ax = std::abs(x);
        const i64 ay = std::abs(y);
        if (ax * 10000 >= ay * 4142) {
            b |= x < 0 ? BUTTON_LEFT : BUTTON_RIGHT;
        }
        if (ay * 10000 >= ax * 4142) {
            b |= y < 0 ? BUTTON_DOWN : BUTTON_UP;  // No jump: that would happen by accident while running
        }
    }
    b |= held(PAD_LEFT) ? BUTTON_LEFT : 0u;
    b |= held(PAD_RIGHT) ? BUTTON_RIGHT : 0u;
    b |= held(PAD_UP) ? (BUTTON_UP | BUTTON_JUMP) : 0u;  // Like the Up key
    b |= held(PAD_DOWN) ? BUTTON_DOWN : 0u;
    b |= held(PAD_A) ? BUTTON_JUMP : 0u;
    b |= (held(PAD_X) || state.right_trigger >= kTrigger) ? BUTTON_FIRE : 0u;
    b |= held(PAD_B | PAD_Y) ? BUTTON_ACTION : 0u;
    return static_cast<u16>(b);
}

Gamepad::Gamepad(Reader reader) noexcept : reader_(reader), loaded_(reader != nullptr) {}

bool Gamepad::poll(u64 now_ms, GamepadState& out) noexcept {
    out = GamepadState{};
    if (!loaded_) {
        load();
    }
    if (reader_ == nullptr && get_state_ == nullptr) {
        return false;
    }
    if (slot_ < kSlots) {
        if (read(slot_, out)) {
            return true;
        }
        out = GamepadState{};
        slot_ = kSlots;
        next_search_ = now_ms + kSearchMs;
        return false;
    }
    if (now_ms < next_search_) {
        return false;
    }
    // Asking for a pad that is not there takes long, so later on only one place is tried at a time.
    for (u32 tries = searched_ ? 1u : kSlots; tries > 0u; --tries) {
        const u32 slot = next_slot_;
        next_slot_ = (next_slot_ + 1u) % kSlots;
        if (read(slot, out)) {
            slot_ = slot;
            next_slot_ = slot;  // Where to look first when it is gone
            break;
        }
        out = GamepadState{};
    }
    searched_ = true;
    next_search_ = now_ms + kSearchMs;
    return slot_ < kSlots;
}

#if defined(_WIN32)

static_assert(PAD_UP == XINPUT_GAMEPAD_DPAD_UP && PAD_DOWN == XINPUT_GAMEPAD_DPAD_DOWN &&
              PAD_LEFT == XINPUT_GAMEPAD_DPAD_LEFT && PAD_RIGHT == XINPUT_GAMEPAD_DPAD_RIGHT &&
              PAD_START == XINPUT_GAMEPAD_START && PAD_A == XINPUT_GAMEPAD_A && PAD_B == XINPUT_GAMEPAD_B &&
              PAD_X == XINPUT_GAMEPAD_X && PAD_Y == XINPUT_GAMEPAD_Y);
static_assert(Gamepad::kSlots == XUSER_MAX_COUNT);

using GetState = DWORD(WINAPI*)(DWORD, XINPUT_STATE*);

Gamepad::~Gamepad() {
    if (library_ != nullptr) {
        FreeLibrary(static_cast<HMODULE>(library_));
    }
}

void Gamepad::load() noexcept {
    loaded_ = true;
    for (const wchar_t* name : {L"xinput1_4.dll", L"xinput9_1_0.dll"}) {
        // Only from the system folder, never one that lies next to a downloaded game
        const HMODULE library = LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (library == nullptr) {
            continue;
        }
        if (const FARPROC proc = GetProcAddress(library, "XInputGetState")) {
            library_ = library;
            get_state_ = reinterpret_cast<void*>(proc);
            return;
        }
        FreeLibrary(library);
    }
}

bool Gamepad::read(u32 slot, GamepadState& out) const noexcept {
    if (reader_ != nullptr) {
        return reader_(slot, out);
    }
    XINPUT_STATE state{};
    if (reinterpret_cast<GetState>(get_state_)(slot, &state) != ERROR_SUCCESS) {
        return false;
    }
    out.buttons = state.Gamepad.wButtons;
    out.right_trigger = state.Gamepad.bRightTrigger;
    out.left_x = state.Gamepad.sThumbLX;
    out.left_y = state.Gamepad.sThumbLY;
    return true;
}

#else  // !_WIN32

Gamepad::~Gamepad() = default;
void Gamepad::load() noexcept { loaded_ = true; }
bool Gamepad::read(u32 slot, GamepadState& out) const noexcept {
    if (reader_ == nullptr) {
        out = GamepadState{};
        return false;
    }
    return reader_(slot, out);
}

#endif

}  // namespace geai::platform
