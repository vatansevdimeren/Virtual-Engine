#include "geai/studio.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <io.h>
    #include <windows.h>
#endif

#if defined(_WIN32)
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001u;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

using namespace geai;

namespace {

#if defined(_WIN32)

// Shows UTF-8 in the console and puts its code page back at the end, also after Ctrl+C. While a game
// window is open, Ctrl+C closes that window, and closing the console leaves time to save.
class Utf8Console {
public:
    Utf8Console() {
        before_ = GetConsoleOutputCP();
        SetConsoleCtrlHandler(&on_break, TRUE);
        SetConsoleOutputCP(CP_UTF8);
    }
    ~Utf8Console() {
        restore();
        finished_ = true;
        SetConsoleCtrlHandler(&on_break, FALSE);
    }
    static bool is_closing() noexcept { return closing_; }
    static bool was_interrupted() noexcept { return interrupted_; }
    Utf8Console(const Utf8Console&) = delete;
    Utf8Console& operator=(const Utf8Console&) = delete;

private:
    static void restore() noexcept {
        if (before_ != 0u) {
            SetConsoleOutputCP(before_);
        }
    }
    static BOOL WINAPI on_break(DWORD event) {
        interrupted_ = true;
        const bool is_key = event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT;
        closing_ = closing_ || !is_key;
        if (platform::Window::close_from_outside()) {
            if (is_key) {
                return TRUE;
            }
            // Windows ends the program when this returns, and after 5 s in any case.
            for (u32 i = 0; i < 90u && !finished_; ++i) {
                Sleep(50);
            }
        }
        restore();
        return FALSE;  // Go on with the default: end the program
    }

    static inline UINT before_ = 0u;
    static inline std::atomic<bool> closing_{false};
    static inline std::atomic<bool> interrupted_{false};
    static inline std::atomic<bool> finished_{false};
};

bool is_console_output() {
    return _isatty(_fileno(stdout)) != 0;
}

bool is_console_input() {
    DWORD mode = 0;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) != FALSE;
}

void discard_input() {
    if (is_console_input()) {
        FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
    }
}

// Pasted text arrives as key presses, all at once.
bool has_more_input() {
    if (!is_console_input()) {
        return false;
    }
    Sleep(50);
    INPUT_RECORD records[128];
    DWORD count = 0;
    if (PeekConsoleInputW(GetStdHandle(STD_INPUT_HANDLE), records, 128, &count) == FALSE) {
        return false;
    }
    return std::any_of(records, records + count, [](const INPUT_RECORD& r) {
        return r.EventType == KEY_EVENT && r.Event.KeyEvent.bKeyDown != FALSE && r.Event.KeyEvent.uChar.UnicodeChar != 0;
    });
}

// The C runtime cannot read non-ASCII characters from a console reliably, so ask Windows directly.
bool read_line(std::string& out) {
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (GetConsoleMode(input, &mode) == FALSE) {
        return static_cast<bool>(std::getline(std::cin, out));
    }
    std::wstring line;
    while (line.empty() || line.back() != L'\n') {
        wchar_t buffer[512];
        DWORD read = 0;
        if (ReadConsoleW(input, buffer, 512, &read, nullptr) == FALSE || read == 0) {
            return false;
        }
        line.append(buffer, read);
        if (line[0] == L'\x1A') {
            return false;  // Ctrl+Z
        }
    }
    while (!line.empty() && (line.back() == L'\n' || line.back() == L'\r')) {
        line.pop_back();
    }
    out.clear();
    if (!line.empty()) {
        const int length = static_cast<int>(line.size());
        const int n = WideCharToMultiByte(CP_UTF8, 0, line.data(), length, nullptr, 0, nullptr, nullptr);
        out.resize(static_cast<usize>(n));
        WideCharToMultiByte(CP_UTF8, 0, line.data(), length, out.data(), n, nullptr, nullptr);
    }
    return true;
}

// Started with a double click: the console disappears with the program, and with it the message.
void wait_if_console_is_ours() {
    DWORD ids[2];
    if (is_console_input() && is_console_output() && GetConsoleProcessList(ids, 2) == 1u && !Utf8Console::was_interrupted()) {
        std::fputs("\nPress Enter to close.", stdout);
        std::fflush(stdout);
        std::string ignored;
        (void)read_line(ignored);
    }
}

// An exported game has no console to write to.
void show_message(const std::string& text) {
    const int length = static_cast<int>(text.size());
    std::wstring wide(static_cast<usize>(MultiByteToWideChar(CP_UTF8, 0, text.data(), length, nullptr, 0)), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), length, wide.data(), static_cast<int>(wide.size()));
    MessageBoxW(nullptr, wide.c_str(), L"GameEngineForAI", MB_OK | MB_ICONERROR);
}

// Exporting marks the program as one without a console.
bool is_exported() {
    const auto* base = reinterpret_cast<const unsigned char*>(GetModuleHandleW(nullptr));
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    return nt->OptionalHeader.Subsystem == IMAGE_SUBSYSTEM_WINDOWS_GUI;
}

std::string program_path() {
    std::wstring path(32768u, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    path.resize(n);
    const std::u8string text = std::filesystem::path(path).u8string();
    return std::string(text.begin(), text.end());
}

#else

struct Utf8Console {
    Utf8Console() {}
    static bool is_closing() noexcept { return false; }
};

void discard_input() {}
bool has_more_input() { return false; }
void wait_if_console_is_ours() {}
void show_message(const std::string& text) { std::fputs(text.c_str(), stderr); }
bool is_exported() { return false; }

bool is_console_output() {
    return false;
}

bool read_line(std::string& out) {
    return static_cast<bool>(std::getline(std::cin, out));
}

std::string program_path() {
    std::error_code ec;
    const std::u8string text = std::filesystem::read_symlink("/proc/self/exe", ec).u8string();
    return std::string(text.begin(), text.end());
}

#endif

}  // namespace

// argv is UTF-8: see geai_cli.manifest.
int main(int argc, char** argv) {
    const Utf8Console console;
    try {
        studio::StudioIo io{};
        io.print = [](std::string_view text) {
            std::fwrite(text.data(), 1u, text.size(), stdout);
            std::fflush(stdout);
        };
        io.read_line = read_line;
        io.discard_input = discard_input;
        io.has_more_input = has_more_input;
        io.is_closing = &Utf8Console::is_closing;
        io.list_models = [](const ai::LlmConfig& config, std::vector<std::string>& names) {
            return ai::LlmClient(config, ai::make_http_transport()).list_models(names, ai::CancelToken{});
        };
        io.make_model = [](const ai::LlmConfig& config) -> std::unique_ptr<ai::LanguageModel> {
            return std::make_unique<ai::LlmClient>(config, ai::make_http_transport());
        };
        io.play = [](studio::PlayScreen& screen, const std::string& title) { return studio::run_window(screen, title); };
        io.environment = ai::read_environment;
        io.program_path = program_path();
        io.is_interactive = is_console_output();
        std::string game;
        if (studio::read_attached_game(io.program_path, game)) {
            std::string messages;
            io.print = [&messages](std::string_view text) { messages += text; };
            const int code = studio::run_exported(game, io);
            if (code != 0) {
                show_message(messages);
            }
            return code;
        }
        if (is_exported()) {
            show_message("This game file is corrupted or incomplete. Try downloading or copying it again.");
            return 1;
        }
        const int code = studio::run_studio(std::vector<std::string>(argv + 1, argv + argc), io);
        if (code != 0) {
            wait_if_console_is_ours();
        }
        return code;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Unexpected error: %s\n", e.what());
        return 1;
    }
}
