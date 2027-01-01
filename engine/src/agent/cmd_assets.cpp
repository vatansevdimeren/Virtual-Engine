#include "agent/agent_common.hpp"

#include "geai/conflict_checker.hpp"
#include "geai/game_templates.hpp"
#include "geai/pak_archive.hpp"
#include "geai/style.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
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
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <limits>

namespace geai::agent {

namespace {

#if defined(_WIN32)
std::wstring utf8_to_wide(std::string_view input) {
    if (input.empty() || input.size() > static_cast<usize>((std::numeric_limits<int>::max)())) {
        return {};
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, 0u, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<usize>(needed), L'\0');
    const int converted = MultiByteToWideChar(
        CP_UTF8, 0u, input.data(), static_cast<int>(input.size()), out.data(), needed);
    if (converted != needed) {
        return {};
    }
    return out;
}

std::string wide_to_utf8(std::wstring_view input) {
    if (input.empty() || input.size() > static_cast<usize>((std::numeric_limits<int>::max)())) {
        return {};
    }
    const int needed = WideCharToMultiByte(
        CP_UTF8, 0u, input.data(), static_cast<int>(input.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return {};
    }
    std::string out(static_cast<usize>(needed), '\0');
    const int converted = WideCharToMultiByte(
        CP_UTF8, 0u, input.data(), static_cast<int>(input.size()), out.data(), needed, nullptr, nullptr);
    if (converted != needed) {
        return {};
    }
    return out;
}

std::wstring quote_win32_arg(std::wstring_view arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) {
        return std::wstring(arg);
    }
    std::wstring out;
    out.reserve(arg.size() + 4u);
    out.push_back(L'"');
    for (usize i = 0u; i < arg.size(); ++i) {
        usize backslashes = 0u;
        while (i < arg.size() && arg[i] == L'\\') {
            ++backslashes;
            ++i;
        }
        if (i == arg.size()) {
            out.append(backslashes * 2u, L'\\');
            break;
        }
        if (arg[i] == L'"') {
            out.append(backslashes * 2u + 1u, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back(L'"');
    return out;
}

fs::path get_current_executable_path(const char* argv0) {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0u) {
            return fs::path(argv0 ? argv0 : "");
        }
        if (len < buf.size() - 1u) {
            buf.resize(len);
            return fs::path(buf);
        }
        if (buf.size() >= 32768u) {
            return fs::path(argv0 ? argv0 : "");
        }
        buf.resize(buf.size() * 2u);
    }
}

int run_process_stdout_to_stderr(const std::vector<std::string>& args, std::string& out_error) {
    out_error.clear();
    if (args.empty() || args[0].empty()) {
        out_error = "Empty command arguments";
        return -1;
    }

    const std::wstring wexe = utf8_to_wide(args[0]);
    if (wexe.empty()) {
        out_error = "Invalid UTF-8 executable name: " + args[0];
        return -1;
    }

    const DWORD needed = SearchPathW(nullptr, wexe.c_str(), L".exe", 0u, nullptr, nullptr);
    if (needed == 0u) {
        out_error = "Executable not found on PATH: " + args[0];
        return -1;
    }
    std::wstring resolved_exe(static_cast<usize>(needed), L'\0');
    const DWORD written = SearchPathW(nullptr, wexe.c_str(), L".exe", needed, resolved_exe.data(), nullptr);
    if (written == 0u || written >= needed) {
        out_error = "Failed to resolve executable path: " + args[0];
        return -1;
    }
    resolved_exe.resize(written);

    std::wstring cmdline = quote_win32_arg(wexe);
    for (usize i = 1u; i < args.size(); ++i) {
        const std::wstring warg = args[i].empty() ? std::wstring{} : utf8_to_wide(args[i]);
        if (!args[i].empty() && warg.empty()) {
            out_error = "Invalid UTF-8 process argument";
            return -1;
        }
        cmdline.push_back(L' ');
        cmdline += quote_win32_arg(warg);
    }

    std::cout.flush();
    std::cerr.flush();

    HANDLE cur_proc = GetCurrentProcess();
    HANDLE child_err = INVALID_HANDLE_VALUE;
    HANDLE child_in = INVALID_HANDLE_VALUE;
    bool own_err = false;
    bool own_in = false;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE src_err = GetStdHandle(STD_ERROR_HANDLE);
    if (src_err != nullptr && src_err != INVALID_HANDLE_VALUE) {
        if (DuplicateHandle(cur_proc, src_err, cur_proc, &child_err, 0u, TRUE, DUPLICATE_SAME_ACCESS)) {
            own_err = true;
        }
    }
    if (!own_err) {
        child_err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        own_err = (child_err != INVALID_HANDLE_VALUE);
    }

    HANDLE src_in = GetStdHandle(STD_INPUT_HANDLE);
    if (src_in != nullptr && src_in != INVALID_HANDLE_VALUE) {
        if (DuplicateHandle(cur_proc, src_in, cur_proc, &child_in, 0u, TRUE, DUPLICATE_SAME_ACCESS)) {
            own_in = true;
        }
    }
    if (!own_in) {
        child_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        own_in = (child_in != INVALID_HANDLE_VALUE);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = own_err ? child_err : INVALID_HANDLE_VALUE;
    si.hStdError = own_err ? child_err : INVALID_HANDLE_VALUE;
    si.hStdInput = own_in ? child_in : INVALID_HANDLE_VALUE;

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(
        resolved_exe.c_str(),
        cmdline.data(),
        nullptr,
        nullptr,
        TRUE,
        0u,
        nullptr,
        nullptr,
        &si,
        &pi);

    if (own_err && child_err != INVALID_HANDLE_VALUE) {
        CloseHandle(child_err);
    }
    if (own_in && child_in != INVALID_HANDLE_VALUE) {
        CloseHandle(child_in);
    }

    if (!ok) {
        out_error = "CreateProcessW failed with error " + std::to_string(GetLastError());
        return -1;
    }

    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1u;
    if (wait_rc != WAIT_OBJECT_0 || !GetExitCodeProcess(pi.hProcess, &exit_code)) {
        out_error = "Failed waiting for child process";
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return -1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}

bool is_cl_exe_on_path() {
    return SearchPathW(nullptr, L"cl.exe", nullptr, 0u, nullptr, nullptr) > 0u;
}

std::string query_vswhere_install_path() {
    std::wstring pf86(MAX_PATH, L'\0');
    const DWORD len = GetEnvironmentVariableW(L"ProgramFiles(x86)", pf86.data(), static_cast<DWORD>(pf86.size()));
    std::wstring vswhere_path;
    if (len > 0u && len < pf86.size()) {
        pf86.resize(len);
        vswhere_path = pf86 + L"\\Microsoft Visual Studio\\Installer\\vswhere.exe";
    } else {
        vswhere_path = L"C:\\Program Files (x86)\\Microsoft Visual Studio\\Installer\\vswhere.exe";
    }
    std::error_code ec;
    if (!fs::exists(fs::path(vswhere_path), ec) || ec) {
        return {};
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0u)) {
        return {};
    }
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0u);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write_pipe;
    si.hStdError = write_pipe;
    si.hStdInput = INVALID_HANDLE_VALUE;

    std::wstring cmdline = quote_win32_arg(vswhere_path) +
                           L" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath";
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(
        vswhere_path.c_str(),
        cmdline.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        nullptr,
        &si,
        &pi);
    CloseHandle(write_pipe);
    if (!ok) {
        CloseHandle(read_pipe);
        return {};
    }

    std::string output;
    char buf[512];
    DWORD bytes_read = 0u;
    while (ReadFile(read_pipe, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0u) {
        output.append(buf, bytes_read);
    }
    CloseHandle(read_pipe);
    WaitForSingleObject(pi.hProcess, 5000u);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    const usize nl = output.find_first_of("\r\n");
    if (nl != std::string::npos) {
        output.resize(nl);
    }
    while (!output.empty() && (output.back() == ' ' || output.back() == '\t')) {
        output.pop_back();
    }
    return output;
}

std::string find_vcvars64_bat() {
    const char* const candidates[] = {
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Professional\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Enterprise\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\Professional\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\Enterprise\\VC\\Auxiliary\\Build\\vcvars64.bat",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat",
    };
    std::error_code ec;
    for (const char* cand : candidates) {
        ec.clear();
        if (fs::exists(fs::path(cand), ec) && !ec) {
            return std::string(cand);
        }
    }
    const std::string vs_install = query_vswhere_install_path();
    if (!vs_install.empty()) {
        const fs::path p = fs::path(vs_install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat";
        ec.clear();
        if (fs::exists(p, ec) && !ec) {
            return p.string();
        }
    }
    return {};
}

int run_cmd_shell_stdout_to_stderr(const std::string& shell_cmd, std::string& out_error) {
    out_error.clear();
    if (shell_cmd.empty() || shell_cmd.size() >= 1024u) {
        out_error = "Invalid shell command length";
        return -1;
    }
    const std::wstring inner = utf8_to_wide(shell_cmd);
    if (inner.empty()) {
        out_error = "Failed to convert shell command to UTF-16";
        return -1;
    }
    const std::wstring wcmd = L"cmd.exe /c \"" + inner + L"\"";
    std::wstring mutable_cmd = wcmd;

    std::cout.flush();
    std::cerr.flush();

    HANDLE cur_proc = GetCurrentProcess();
    HANDLE child_err = INVALID_HANDLE_VALUE;
    HANDLE child_in = INVALID_HANDLE_VALUE;
    bool own_err = false;
    bool own_in = false;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE src_err = GetStdHandle(STD_ERROR_HANDLE);
    if (src_err != nullptr && src_err != INVALID_HANDLE_VALUE) {
        if (DuplicateHandle(cur_proc, src_err, cur_proc, &child_err, 0u, TRUE, DUPLICATE_SAME_ACCESS)) {
            own_err = true;
        }
    }
    if (!own_err) {
        child_err = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        own_err = (child_err != INVALID_HANDLE_VALUE);
    }

    HANDLE src_in = GetStdHandle(STD_INPUT_HANDLE);
    if (src_in != nullptr && src_in != INVALID_HANDLE_VALUE) {
        if (DuplicateHandle(cur_proc, src_in, cur_proc, &child_in, 0u, TRUE, DUPLICATE_SAME_ACCESS)) {
            own_in = true;
        }
    }
    if (!own_in) {
        child_in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        own_in = (child_in != INVALID_HANDLE_VALUE);
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = own_err ? child_err : INVALID_HANDLE_VALUE;
    si.hStdError = own_err ? child_err : INVALID_HANDLE_VALUE;
    si.hStdInput = own_in ? child_in : INVALID_HANDLE_VALUE;

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(
        nullptr,
        mutable_cmd.data(),
        nullptr,
        nullptr,
        TRUE,
        0u,
        nullptr,
        nullptr,
        &si,
        &pi);

    if (own_err && child_err != INVALID_HANDLE_VALUE) {
        CloseHandle(child_err);
    }
    if (own_in && child_in != INVALID_HANDLE_VALUE) {
        CloseHandle(child_in);
    }
    if (!ok) {
        out_error = "CreateProcessW failed with error " + std::to_string(GetLastError());
        return -1;
    }

    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1u;
    if (wait_rc != WAIT_OBJECT_0 || !GetExitCodeProcess(pi.hProcess, &exit_code)) {
        out_error = "Failed waiting for child process";
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return -1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}
#else
fs::path get_current_executable_path(const char* argv0) {
    return fs::path(argv0 ? argv0 : "");
}

int run_process_stdout_to_stderr(const std::vector<std::string>& args, std::string& out_error) {
    out_error.clear();
    if (args.empty() || args[0].empty()) {
        out_error = "Empty command arguments";
        return -1;
    }

    std::cout.flush();
    std::cerr.flush();

    std::vector<char*> argv_exec;
    argv_exec.reserve(args.size() + 1u);
    for (const std::string& a : args) {
        argv_exec.push_back(const_cast<char*>(a.c_str()));
    }
    argv_exec.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        out_error = "fork failed";
        return -1;
    }
    if (pid == 0) {
        if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            ::_exit(126);
        }
        ::execvp(argv_exec[0], argv_exec.data());
        ::_exit(127);
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            out_error = "waitpid failed";
            return -1;
        }
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    out_error = "Child process terminated abnormally";
    return -1;
}
#endif

}  // namespace

// ============================================================================
// Command: scaffold (Generate ABI v4 System Source, Manifest & Optional Shader)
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
// Command: capabilities (Compact Machine-Readable Engine Toolset Discovery)
// ============================================================================

int cmd_capabilities() {
    std::cout
        << "{"
        << "\"ok\":true,"
        << "\"engine\":\"Virtual Engine (GameEngineForAI)\","
        << "\"version\":\"11.0.0\","
        << "\"abi_version\":\"5.6\","
        << "\"module_abi_version\":" << GEAI_MODULE_API_VERSION << ","
        << "\"zero_mcp\":true,"
        << "\"zero_third_party_deps\":true,"
        << "\"cli_commands\":["
        << "\"capabilities\",\"daemon\",\"style-init\",\"asset-gen\",\"asset-gen-3d\",\"sfx-gen\",\"asset-cook\",\"asset-cook-3d\",\"asset-verify\",\"audit-visual\",\"new-game\",\"build-game\",\"qa-gate\",\"playtest-bot\",\"package\","
        << "\"scene-validate\",\"scene-patch\",\"input-validate\",\"level-validate\",\"level3d-validate\",\"level3d-preview\",\"level3d-patch\",\"vfx-init\",\"vfx-validate\",\"vfx-preview\",\"mat-init\",\"mat-validate\",\"mat-preview\",\"fx-init\",\"fx-validate\",\"fx-preview\",\"test-scenario\","
        << "\"verify-conflicts\",\"module-run\",\"context-dump\",\"render-3d-demo\","
        << "\"check-shader\",\"diff-png\",\"inspect-dll\",\"benchmark\",\"scaffold\""
        << "],"
        << "\"game_templates\":[\"topdown\",\"platformer\",\"fps3d\",\"racing3d\"],"
        << "\"style_presets\":[\"tactical_clean\",\"pixel_art\",\"noir\",\"cozy_pastel\",\"retro_crt\",\"cyberpunk\",\"custom\"],"
        << "\"asset_generators\":[\"hd_hero\",\"hd_enemy\",\"hd_orb\",\"hd_tile\",\"hd_crate\",\"vector_json\",\"brick\",\"metal\",\"wood\",\"grass\",\"water\",\"grid\",\"hero_sheet\",\"enemy_sheet\"],"
        << "\"host_callbacks\":["
        << "\"set_camera_2d\",\"emit_quad\",\"emit_light\",\"emit_debug_box\",\"emit_text\",\"emit_sfx\",\"log_msg\","
        << "\"publish_event\",\"poll_events\",\"set_camera_3d\",\"emit_mesh_3d\",\"emit_light_3d\",\"emit_sfx_spatial\",\"set_music_state\",\"emit_ui_rect\","
        << "\"create_texture_rgba8\",\"load_texture_png\",\"load_mesh_obj\",\"emit_occluder_2d\",\"set_post_process\",\"set_fog_3d\","
        << "\"set_skybox_3d\",\"emit_mesh_3d_pbr\",\"emit_billboard_3d\",\"create_mesh_3d\",\"load_mesh_glb\",\"load_wav_clip\",\"play_wav_clip\","
        << "\"set_post_process_v2\",\"set_shadow_config_3d\",\"create_skinned_mesh_3d\",\"emit_mesh_3d_skinned\",\"emit_debug_box_3d\",\"destroy_texture\",\"mount_pak\",\"set_audio_listener_3d\","
        << "\"play_wav_clip_ex\",\"play_wav_clip_3d\",\"set_audio_reverb\",\"emit_decal_3d\",\"emit_water_3d\","
        << "\"load_glb_scene\",\"sample_glb_animation\","
        << "\"set_cursor_locked\",\"set_window_title\",\"set_fullscreen\",\"set_vsync\",\"request_quit\","
        << "\"play_wav_voice\",\"stop_wav_voice\",\"update_wav_voice_3d\",\"set_audio_bus_volume\",\"save_write\",\"save_read\",\"report_entity_meta\","
        << "\"physics_3d_clear\",\"physics_3d_add_box\",\"physics_3d_raycast\",\"physics_3d_sphere_overlap\","
        << "\"ui_button\",\"ui_slider\",\"emit_line_3d\",\"emit_sphere_wire_3d\",\"emit_line_2d\",\"emit_mesh_3d_pbr_v2\",\"load_input_map\",\"is_action_down\","
        << "\"physics_3d_add_dynamic_box\",\"physics_3d_step\",\"physics_3d_get_body_pos\",\"physics_3d_set_body_vel\","
        << "\"emit_mesh_3d_skinned_pbr_v2\","
        << "\"physics_3d_add_sphere\",\"physics_3d_remove_body\",\"camera_screen_to_ray_3d\",\"nav_3d_clear\",\"nav_3d_add_poly\",\"nav_3d_find_path\","
        << "\"get_last_error\","
        << "\"emit_spot_light_3d\",\"physics_3d_add_capsule\",\"character_3d_move_and_slide\",\"blend_glb_animations\","
        << "\"physics_3d_get_body_rot\",\"physics_3d_set_body_rot\",\"physics_3d_get_body_ang_vel\",\"physics_3d_set_body_ang_vel\","
        << "\"physics_3d_apply_impulse_at_point\",\"physics_3d_set_body_sleeping\",\"physics_3d_is_body_sleeping\",\"physics_3d_poll_contacts\","
        << "\"world_to_screen_3d\",\"emit_mesh_3d_pbr_v3\",\"measure_text\",\"emit_text_ex\",\"emit_ui_image\","
        << "\"update_mesh_3d\",\"emit_mesh_3d_instanced\",\"set_directional_light_3d\",\"emit_billboard_3d_ex\",\"emit_decal_3d_ex\",\"emit_trail_3d\","
        << "\"physics_3d_set_body_material\",\"physics_3d_set_body_filter\",\"physics_3d_add_joint\",\"physics_3d_remove_joint\","
        << "\"physics_3d_raycast_all\",\"physics_3d_sphere_cast\",\"camera_is_aabb_visible_3d\",\"camera_spring_arm_3d\","
        << "\"emit_ui_rounded_rect\",\"emit_ui_circle\",\"update_wav_voice_3d_ex\",\"set_post_process_sharpen\","
        << "\"set_viewport_3d\",\"create_terrain_3d\",\"terrain_3d_sample_height\",\"spline_3d_create\",\"spline_3d_sample\",\"spline_3d_destroy\","
        << "\"ik_solve_two_bone_3d\",\"physics_3d_get_body_vel\",\"physics_3d_set_body_pos\",\"physics_3d_add_force\",\"physics_3d_add_torque\","
        << "\"emit_sfx_material_3d\",\"audio_3d_add_reverb_zone\",\"audio_3d_clear_reverb_zones\","
        << "\"set_post_process_v3\",\"physics_3d_set_terrain\",\"physics_3d_set_body_flags\",\"physics_3d_add_joint_ex\",\"physics_3d_debug_draw\","
        << "\"particle_3d_create_emitter\",\"particle_3d_update_emitter\",\"particle_3d_burst\",\"particle_3d_step\",\"particle_3d_destroy_emitter\","
        << "\"set_post_process_v4\",\"vehicle_3d_create\",\"vehicle_3d_step\",\"vehicle_3d_get_state\",\"vehicle_3d_destroy\","
        << "\"camera_rig_3d_create\",\"camera_rig_3d_update\",\"camera_rig_3d_add_trauma\",\"camera_rig_3d_destroy\","
        << "\"ik_solve_fabrik_3d\",\"set_time_of_day_3d\",\"audio_set_bus_lowpass\","
        << "\"mesh_lod_group_create\",\"emit_mesh_3d_lod\",\"mesh_lod_group_destroy\","
        << "\"verlet_chain_3d_create\",\"verlet_chain_3d_set_pin\",\"verlet_chain_3d_step\",\"verlet_chain_3d_destroy\","
        << "\"step_atmosphere_3d\","
        << "\"net_udp_bind\",\"net_udp_send\",\"net_udp_recv\",\"net_udp_close\","
        << "\"net_rollback_create\",\"net_rollback_submit_input\",\"net_rollback_step\",\"net_rollback_destroy\""
        << "],"
        << "\"render_features\":[\"dx11_2d\",\"dx11_3d\",\"fxaa\",\"hd_truetype_font\",\"cook_torrance_ggx_pbr\",\"directional_3d_shadow_map_pcf\",\"csm_3_cascade_3072x1024\",\"spot_shadow_map_1024x1024\",\"procedural_3d_skybox\",\"pbr_normal_orm_maps\",\"gpu_instancing_3d\",\"billboards_3d\",\"dynamic_2d_shadows\",\"hdr_bloom\",\"custom_hlsl\",\"hd_vector_sdf_4x_ssaa\",\"sprite_atlas\",\"obj_meshes\",\"gltf_2_0_glb\",\"skeletal_animation_lbs\",\"fog_3d\",\"headless_png_strip\",\"live_context_window\",\"ssao\",\"color_grading\",\"decals_3d\",\"water_3d\",\"gpu_skinning_3d\",\"skinned_shadows_3d\",\"frustum_culling_3d\",\"emissive_map\",\"mipmaps_aniso_16x\",\"alpha_sort_3d\",\"gpu_frame_timing\",\"gerstner_water\",\"height_fog\",\"normal_ssao\",\"bloom_9tap\",\"spot_lights_3d\",\"bloom_pyramid_2lvl\",\"uv_tiling_3d\",\"toon_cel_shading\",\"toon_inverted_hull_outline\",\"toon_custom_outline_color\",\"unlit_shading\",\"textured_ui_image\",\"tonemap_agx_aces_neutral\",\"bokeh_dof\",\"volumetric_sun_shafts\",\"cas_sharpen\",\"screen_space_reflections\",\"persistent_3d_particle_emitters\",\"foliage_wind_sway\",\"terrain_triplanar_splatting\"],"
        << "\"wired_runtime_systems\":[\"dx11_2d_3d\",\"pbr_cutout_blend_double_sided\",\"shadows_2048_pcf\",\"csm_3_cascade_shadows\",\"spot_shadow_map\",\"hdri_equirectangular_skybox\",\"gpu_skinning_hierarchy_blending\",\"gltf_2_0_multi_mesh\",\"obj_mtl_loader\",\"physics_3d_raycast_overlap\",\"physics_3d_terrain_collider\",\"physics_3d_ccd_kinematic\",\"physics_3d_joints_fixed_hinge_slider\",\"vehicle_3d_4wheel_raycast\",\"camera_rig_3d_cinemachine\",\"ik_two_bone_and_fabrik\",\"time_of_day_3d_weather\",\"persistent_3d_particle_emitters\",\"immediate_ui_widgets\",\"input_map_runtime\",\"full_keyboard_raw_mouse_lock_gamepad\",\"audio_voices_buses_3d_reverb\",\"audio_doppler_reverb_zones\",\"audio_bus_lowpass_dsp\",\"sandboxed_save_load\",\"gpak_vfs\",\"utf8_ttf_font_atlas\",\"rgba_png_pipeline\",\"seh_crash_guard\",\"stateful_daemon_session\",\"set_of_mark_som\",\"multi_cam_and_debug_buffers\",\"proc_3d_and_sfx_cli\",\"mipmaps_aniso_16x\",\"alpha_sort_3d\",\"gpu_frame_timing\",\"navmesh_3d_runtime\",\"camera_picking_3d\",\"get_last_error\",\"heatmap\",\"entity_inspector\",\"texture_dedup\",\"character_controller_3d_runtime\",\"animation_crossfade_runtime\",\"rigid_body_3d_rotation_contacts\",\"world_to_screen_3d\",\"styled_text_ui\",\"anomaly_diagnostics\",\"post_process_v4_ssr_dof_godrays_cas\",\"mesh_lod_auto_frustum_culling\",\"verlet_rope_cloth_3d\",\"dynamic_atmosphere_step\",\"rollback_netcode_udp_runtime\",\"audio_per_bus_lowpass_dsp\"],"
        << "\"header_only_libraries\":[\"behavior_tree_utility_ai\",\"navmesh_3d_rvo\",\"tactical_goap_eqs\",\"ik_two_bone_fabrik\",\"motion_matching_active_ragdoll\",\"heightmap_terrain\",\"vehicle_4wheel_physics\",\"character_controller_3d\",\"obb_mesh_ccd_physics\",\"rollback_netcode_udp\",\"rpg_dialogue_quest_crafting\",\"combat_frame_data\",\"world_streaming_frustum\",\"render_graph\",\"reflection\",\"destruction_acoustics\",\"splines_triggers\",\"atmosphere_weather\",\"cinemachine_i18n\"],"
        << "\"anti_slop_gates\":[\"BLACK_SCREEN\",\"LOW_COLOR_VARIETY\",\"MONOCHROME_SLOP\",\"LOW_CONTRAST\",\"LOW_DETAIL_PRIMITIVES\",\"FROZEN_FRAMES\"]"
        << "}\n";
    return 0;
}

// ============================================================================
// Command: style-init (Generate User-Editable Art Direction & QA Contract)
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
// Command: new-game (Non-Slop Multi-Agent Starter Game Generator)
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

    std::string path_err;
    if (!is_safe_workspace_dir_path(game_dir, path_err)) {
        print_json_error(path_err);
        return 1;
    }

    fs::path root(game_dir);
    root = root.lexically_normal();
    while (root.has_relative_path() && !root.has_filename()) {
        const fs::path parent = root.parent_path();
        if (parent == root) {
            break;
        }
        root = parent;
    }

    const std::string ident = geai::templates::detail::sanitize_ident(game_name);
    const fs::path manifests_dir = root / "manifests";
    const fs::path systems_dir = root / "systems";
    const fs::path assets_dir = root / "assets";
    const fs::path style_path = root / "style.json";
    const fs::path state_path = root / (ident + "_state.hpp");
    const fs::path module_path = root / (ident + "_module.cpp");
    const fs::path manifest_path = manifests_dir / "core_loop.manifest.json";
    const fs::path scenario_path = root / "smoke.scenario.json";
    const fs::path cmake_path = root / "CMakeLists.txt";
    const fs::path input_map_path = root / "input_map.json";

    const fs::path target_files[] = {
        style_path, state_path, module_path, manifest_path,
        scenario_path, cmake_path, input_map_path
    };
    std::error_code ec;
    for (const fs::path& fp : target_files) {
        ec.clear();
        const bool exists = fs::exists(fp, ec);
        if (ec) {
            print_json_error("Failed to inspect target path: " + normalize_slashes(fp.string()) + " (" + ec.message() + ")");
            return 1;
        }
        if (exists) {
            print_json_error("File already exists (refusing to overwrite): " + normalize_slashes(fp.string()));
            return 1;
        }
    }

    std::vector<fs::path> dirs_to_create;
    {
        fs::path cur = root;
        while (!cur.empty()) {
            ec.clear();
            const bool exists = fs::exists(cur, ec);
            if (ec) {
                print_json_error("Failed to inspect directory: " + normalize_slashes(cur.string()) + " (" + ec.message() + ")");
                return 1;
            }
            if (exists) {
                break;
            }
            dirs_to_create.push_back(cur);
            const fs::path parent = cur.parent_path();
            if (parent == cur) {
                break;
            }
            cur = parent;
        }
        std::reverse(dirs_to_create.begin(), dirs_to_create.end());
        for (const fs::path& sub : {manifests_dir, systems_dir, assets_dir}) {
            ec.clear();
            const bool exists = fs::exists(sub, ec);
            if (ec) {
                print_json_error("Failed to inspect directory: " + normalize_slashes(sub.string()) + " (" + ec.message() + ")");
                return 1;
            }
            if (!exists) {
                dirs_to_create.push_back(sub);
            }
        }
    }

    std::vector<fs::path> created_dirs;
    std::vector<fs::path> created_files;
    auto rollback = [&]() {
        std::error_code rm_ec;
        for (auto it = created_files.rbegin(); it != created_files.rend(); ++it) {
            rm_ec.clear();
            fs::remove(*it, rm_ec);
        }
        for (auto it = created_dirs.rbegin(); it != created_dirs.rend(); ++it) {
            rm_ec.clear();
            fs::remove(*it, rm_ec);
        }
    };

    for (const fs::path& dir : dirs_to_create) {
        ec.clear();
        const bool created = fs::create_directory(dir, ec);
        if (created) {
            created_dirs.push_back(dir);
            continue;
        }
        if (ec || !fs::is_directory(dir, ec)) {
            rollback();
            print_json_error("Failed to create game directory: " + normalize_slashes(dir.string()) +
                             (ec ? (" (" + ec.message() + ")") : ""));
            return 1;
        }
    }

    const std::string module_rel = normalize_slashes(module_path.string());
    const geai::templates::GenreTemplate genre = geai::templates::parse_template_name(tmpl_name);
    const geai::templates::GeneratedGameFiles gen =
        geai::templates::generate_game_template(game_name, genre, preset, module_rel);

    const std::pair<const fs::path*, const std::string*> outputs[] = {
        {&style_path, &gen.style_json},
        {&state_path, &gen.state_hpp},
        {&module_path, &gen.module_cpp},
        {&manifest_path, &gen.manifest_json},
        {&scenario_path, &gen.scenario_json},
        {&cmake_path, &gen.cmake_lists},
        {&input_map_path, &gen.input_map_json}
    };
    std::string io_err;
    for (const auto& [fp, content] : outputs) {
        if (!write_text_file_exclusive(*fp, *content, io_err)) {
            rollback();
            print_json_error(io_err);
            return 1;
        }
        created_files.push_back(*fp);
    }

    std::cout << "{\"ok\":true"
              << ",\"command\":\"new-game\""
              << ",\"name\":\"" << json_escape(game_name) << "\""
              << ",\"template\":\"" << json_escape(tmpl_name) << "\""
              << ",\"style_preset\":\"" << json_escape(preset) << "\""
              << ",\"style_file\":\"" << json_escape(normalize_slashes(style_path.string())) << "\""
              << ",\"module\":\"" << json_escape(module_rel) << "\""
              << ",\"manifest\":\"" << json_escape(normalize_slashes(manifest_path.string())) << "\""
              << ",\"scenario\":\"" << json_escape(normalize_slashes(scenario_path.string())) << "\""
              << ",\"cmake\":\"" << json_escape(normalize_slashes(cmake_path.string())) << "\""
              << ",\"input_map\":\"" << json_escape(normalize_slashes(input_map_path.string())) << "\"}\n";
    return 0;
}

// ============================================================================
// Command: build-game (Standalone CMake Build Wrapper for Scaffolded Games)
// ============================================================================

int cmd_build_game(int argc, char** argv) {
    std::string game_dir;
    std::string config = "Debug";
    std::string engine_include;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config = argv[++i];
        } else if (arg == "--engine-include" && i + 1 < argc) {
            engine_include = argv[++i];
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

    if (game_dir.empty()) {
        print_json_error("Usage: geai_agent build-game <game_dir> [--config Debug|Release] [--engine-include <path>]");
        return 1;
    }
    if (config != "Debug" && config != "Release") {
        print_json_error("Invalid --config value (expected Debug or Release): " + config);
        return 1;
    }

    auto strip_trailing_seps = [](std::string& p) {
        while (p.size() > 1u && (p.back() == '/' || p.back() == '\\')) {
            if (p.size() == 3u && p[1] == ':') break;
            p.pop_back();
        }
    };
    auto has_unsafe_path_chars = [](std::string_view s) {
        for (char c : s) {
            if (static_cast<unsigned char>(c) < 0x20u ||
                c == '"' || c == '&' || c == '|' || c == ';' || c == '`' ||
                c == '$' || c == '^' || c == '%' || c == '<' || c == '>' ||
                c == '!' || c == '\'') {
                return true;
            }
        }
        return false;
    };

    strip_trailing_seps(game_dir);
    strip_trailing_seps(engine_include);

    if (game_dir.empty() || game_dir[0] == '-') {
        print_json_error("Invalid game directory path (must not be empty or start with '-'): " + game_dir);
        return 1;
    }
    if (!engine_include.empty() && engine_include[0] == '-') {
        print_json_error("Invalid --engine-include path (must not start with '-'): " + engine_include);
        return 1;
    }
    if (has_unsafe_path_chars(game_dir)) {
        print_json_error("Invalid characters in game directory path: " + game_dir);
        return 1;
    }
    if (has_unsafe_path_chars(engine_include)) {
        print_json_error("Invalid characters in --engine-include path: " + engine_include);
        return 1;
    }

    std::error_code ec;
    const fs::path root = fs::path(game_dir);
    const fs::path cmake_file = root / "CMakeLists.txt";
    if (!fs::exists(cmake_file, ec) || !fs::is_regular_file(cmake_file, ec)) {
        print_json_error("Missing CMakeLists.txt in game directory: " + normalize_slashes(cmake_file.string()));
        return 1;
    }

    if (engine_include.empty()) {
        const fs::path candidates[] = {
            fs::path("engine") / "include",
            fs::path("..") / "engine" / "include",
            fs::path("..") / ".." / "engine" / "include"
        };
        for (const fs::path& cand : candidates) {
            ec.clear();
            if (fs::exists(cand / "geai" / "module_api.h", ec)) {
                ec.clear();
                engine_include = fs::weakly_canonical(cand, ec).generic_string();
                if (engine_include.empty()) {
                    engine_include = cand.generic_string();
                }
                break;
            }
        }
    }
    if (engine_include.empty()) {
        print_json_error("Could not auto-detect engine/include; pass --engine-include <path>");
        return 1;
    }
    strip_trailing_seps(engine_include);
    if (engine_include.empty() || engine_include[0] == '-' || has_unsafe_path_chars(engine_include)) {
        print_json_error("Invalid characters in resolved engine include path: " + engine_include);
        return 1;
    }

    const std::string root_gen = root.generic_string();
    const fs::path build_dir = root / "build";
    const std::string build_gen = build_dir.generic_string();
    const std::string inc_gen = fs::path(engine_include).generic_string();
    const auto t0 = std::chrono::steady_clock::now();

    std::string launch_err;
    int rc = 1;
#if defined(_WIN32)
    std::string vcvars_path;
    if (!is_cl_exe_on_path()) {
        vcvars_path = find_vcvars64_bat();
    }
    if (!vcvars_path.empty()) {
        const std::string shell_cmd =
            "call \"" + vcvars_path + "\" >nul && cmake -S \"" + root_gen +
            "\" -B \"" + build_gen + "\" -DGEAI_ENGINE_INCLUDE=\"" + inc_gen +
            "\" 1>&2 && cmake --build \"" + build_gen + "\" --config " + config + " 1>&2";
        rc = run_cmd_shell_stdout_to_stderr(shell_cmd, launch_err);
    } else
#endif
    {
        const std::vector<std::string> cfg_args = {
            "cmake", "-S", root_gen, "-B", build_gen, "-DGEAI_ENGINE_INCLUDE=" + inc_gen
        };
        rc = run_process_stdout_to_stderr(cfg_args, launch_err);
        if (rc == 0 && launch_err.empty()) {
            const std::vector<std::string> bld_args = {
                "cmake", "--build", build_gen, "--config", config
            };
            rc = run_process_stdout_to_stderr(bld_args, launch_err);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string dll_path;
    ec.clear();
    if (rc == 0 && fs::exists(build_dir, ec)) {
        const fs::path cfg_dir = build_dir / config;
        ec.clear();
        const fs::path scan_dir = fs::exists(cfg_dir, ec) ? cfg_dir : build_dir;
        const std::string expected_stem = geai::templates::detail::sanitize_ident(root.filename().string());
        std::vector<fs::path> found_dlls;
        ec.clear();
        for (const auto& entry : fs::directory_iterator(scan_dir, ec)) {
            if (ec) break;
            std::error_code file_ec;
            if (!entry.is_regular_file(file_ec)) continue;
            const std::string ext = entry.path().extension().string();
            if (ext == ".dll" || ext == ".so" || ext == ".dylib") {
                found_dlls.push_back(entry.path());
            }
        }
        std::sort(found_dlls.begin(), found_dlls.end());
        for (const fs::path& p : found_dlls) {
            const std::string stem = p.stem().string();
            if (stem == expected_stem || stem == ("lib" + expected_stem)) {
                dll_path = normalize_slashes(p.string());
                break;
            }
        }
        if (dll_path.empty() && !found_dlls.empty()) {
            dll_path = normalize_slashes(found_dlls.front().string());
        }
    }

    const bool ok = (rc == 0 && launch_err.empty());
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"game_dir\":\"" << json_escape(normalize_slashes(root.string())) << "\""
              << ",\"config\":\"" << json_escape(config) << "\""
              << ",\"build_dir\":\"" << json_escape(normalize_slashes(build_dir.string())) << "\""
              << ",\"dll\":\"" << json_escape(dll_path) << "\""
              << ",\"elapsed_ms\":" << format_double(elapsed_ms);
    if (!launch_err.empty()) {
        std::cout << ",\"error\":\"" << json_escape(launch_err) << "\"";
    }
    std::cout << "}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command: package (Bundle DLL, Host Runner, assets.gpak & Launchers)
// ============================================================================

int cmd_package(int argc, char** argv) {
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
        } else {
            print_json_error("Unknown or incomplete flag for package: " + std::string(a));
            return 1;
        }
    }
    std::error_code ec;
    if (out_dir.empty() || !std::filesystem::exists(dll_path, ec) || ec ||
        !std::filesystem::is_regular_file(dll_path, ec) || ec) {
        print_json_error("Missing --out <dir> or DLL does not exist.");
        return 1;
    }
    if (game_name.empty()) {
        print_json_error("Game name must not be empty.");
        return 1;
    }
    for (char ch : game_name) {
        if (static_cast<unsigned char>(ch) < 0x20u || ch == '\0') {
            print_json_error("Invalid control character in --name.");
            return 1;
        }
    }

#if defined(_WIN32)
    const std::string dll_filename = wide_to_utf8(dll_path.filename().wstring());
#else
    const std::string dll_filename = dll_path.filename().string();
#endif
    if (!is_safe_launcher_filename(dll_filename)) {
        print_json_error("Invalid DLL filename for launcher scripts (allowed: [A-Za-z0-9._-], no '..', no reserved device names): " + dll_filename);
        return 1;
    }

    // Resolve host runner executable reliably before creating output directory
    const std::filesystem::path exe_path = get_current_executable_path(argv[0]);
    ec.clear();
    const bool has_exe = std::filesystem::exists(exe_path, ec) && !ec &&
                         std::filesystem::is_regular_file(exe_path, ec) && !ec;
#if defined(_WIN32)
    const std::string runner_name = has_exe ? wide_to_utf8(exe_path.filename().wstring()) : std::string("geai_agent.exe");
#else
    const std::string runner_name = has_exe ? exe_path.filename().string() : std::string("geai_agent.exe");
#endif
    if (!is_safe_launcher_filename(runner_name)) {
        print_json_error("Invalid host runner filename for launcher scripts (allowed: [A-Za-z0-9._-], no '..', no reserved device names): " + runner_name);
        return 1;
    }

    ec.clear();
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
    if (has_exe) {
        ec.clear();
        std::filesystem::copy_file(exe_path, out_dir / exe_path.filename(),
                                   std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            print_json_error("Failed to copy host runner: " + ec.message());
            return 1;
        }
    }
    // Pack assets into assets.gpak if --assets provided
    size_t packed_entries = 0u;
    if (!assets_dir.empty()) {
        std::error_code assets_ec;
        if (!std::filesystem::exists(assets_dir, assets_ec) || assets_ec ||
            !std::filesystem::is_directory(assets_dir, assets_ec) || assets_ec) {
            print_json_error("Assets directory does not exist: " + assets_dir.generic_string());
            return 1;
        }
        geai::pak::PakWriter writer;
        std::string pak_err;
        if (!writer.add_directory(assets_dir.string(), "assets", pak_err) ||
            !writer.write_to_file((out_dir / "assets.gpak").string(), pak_err)) {
            print_json_error("Failed to pack assets.gpak: " + pak_err);
            return 1;
        }
        packed_entries = writer.entry_count();
    }
    std::filesystem::create_directories(out_dir / "saves", ec);
    if (ec) {
        print_json_error("Failed to create saves directory: " + ec.message());
        return 1;
    }
    // Write one-click play.bat launcher
    {
        std::ofstream bat(out_dir / "play.bat", std::ios::binary | std::ios::trunc);
        bat << "@echo off\r\n"
            << "cd /d \"%~dp0\"\r\n"
            << "\"" << runner_name << "\" module-run \"" << dll_filename << "\" --window\r\n";
        bat.flush();
        if (!bat.good()) {
            print_json_error("Failed to write play.bat");
            return 1;
        }
    }
    // Write zero-console Windows VBScript launcher
    const std::filesystem::path silent_launcher_path = out_dir / "play_silent.vbs";
    {
        std::ofstream vbs(silent_launcher_path, std::ios::binary | std::ios::trunc);
        vbs << "Dim sh, dll\r\n"
            << "Set sh = CreateObject(\"WScript.Shell\")\r\n"
            << "sh.CurrentDirectory = CreateObject(\"Scripting.FileSystemObject\").GetParentFolderName(WScript.ScriptFullName)\r\n"
            << "dll = \"" << dll_filename << "\"\r\n"
            << "sh.Run \"\"\"" << runner_name << "\"\" module-run \"\"\" & dll & \"\"\" --window\", 0, False\r\n";
        vbs.flush();
        if (!vbs.good()) {
            print_json_error("Failed to write play_silent.vbs");
            return 1;
        }
    }
    std::cout << "{\"ok\":true,\"game\":\"" << json_escape(game_name)
              << "\",\"out_dir\":\"" << json_escape(out_dir.generic_string())
              << "\",\"dll\":\"" << json_escape(dll_filename)
              << "\",\"silent_launcher\":\"" << json_escape(silent_launcher_path.generic_string())
              << "\",\"pak_entries\":" << packed_entries << "}\n";
    return 0;
}

}  // namespace geai::agent
