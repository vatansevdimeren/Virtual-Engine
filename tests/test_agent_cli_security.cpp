#include "geai/json.hpp"
#include "test_support.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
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
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;

#ifndef GEAI_AGENT_EXE
#error "GEAI_AGENT_EXE must be defined"
#endif

#ifndef GEAI_APEX_DLL
#error "GEAI_APEX_DLL must be defined"
#endif

unsigned long current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

std::string read_file_all(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_file_all(const fs::path& path, std::string_view content) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
}

struct ScopedTempDir {
    fs::path path;
    explicit ScopedTempDir(const std::string& name) : path(fs::current_path() / name) {
        std::error_code ec;
        fs::remove_all(path, ec);
        ec.clear();
        fs::create_directories(path, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct ProcResult {
    int exit_code = -1;
    std::string stdout_text;
    std::string stderr_text;
};

#if defined(_WIN32)
std::wstring utf8_to_wide(std::string_view input) {
    if (input.empty() || input.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        return {};
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, 0u, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    const int converted = MultiByteToWideChar(
        CP_UTF8, 0u, input.data(), static_cast<int>(input.size()), out.data(), needed);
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
    out.push_back(L'"');
    for (size_t i = 0u; i < arg.size(); ++i) {
        size_t backslashes = 0u;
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

ProcResult run_agent(const std::vector<std::string>& args,
                     std::string_view stdin_data,
                     const fs::path& io_dir) {
    ProcResult res;
    const fs::path in_path = io_dir / "_proc_in.tmp";
    const fs::path out_path = io_dir / "_proc_out.tmp";
    const fs::path err_path = io_dir / "_proc_err.tmp";
    write_file_all(in_path, stdin_data);

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_in = CreateFileW(in_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE h_out = CreateFileW(out_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                               &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE h_err = CreateFileW(err_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                               &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_in == INVALID_HANDLE_VALUE || h_out == INVALID_HANDLE_VALUE || h_err == INVALID_HANDLE_VALUE) {
        if (h_in != INVALID_HANDLE_VALUE) CloseHandle(h_in);
        if (h_out != INVALID_HANDLE_VALUE) CloseHandle(h_out);
        if (h_err != INVALID_HANDLE_VALUE) CloseHandle(h_err);
        return res;
    }

    const fs::path exe_path(GEAI_AGENT_EXE);
    std::wstring cmdline = quote_win32_arg(exe_path.wstring());
    for (const std::string& a : args) {
        cmdline.push_back(L' ');
        cmdline += quote_win32_arg(utf8_to_wide(a));
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = h_in;
    si.hStdOutput = h_out;
    si.hStdError = h_err;

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(
        exe_path.c_str(), cmdline.data(), nullptr, nullptr, TRUE, 0u,
        nullptr, nullptr, &si, &pi);

    CloseHandle(h_in);
    CloseHandle(h_out);
    CloseHandle(h_err);

    if (ok) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD exit_code = 1u;
        if (GetExitCodeProcess(pi.hProcess, &exit_code)) {
            res.exit_code = static_cast<int>(exit_code);
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        res.stdout_text = read_file_all(out_path);
        res.stderr_text = read_file_all(err_path);
    }

    std::error_code ec;
    fs::remove(in_path, ec);
    fs::remove(out_path, ec);
    fs::remove(err_path, ec);
    return res;
}
#else
ProcResult run_agent(const std::vector<std::string>& args,
                     std::string_view stdin_data,
                     const fs::path& io_dir) {
    ProcResult res;
    const fs::path in_path = io_dir / "_proc_in.tmp";
    const fs::path out_path = io_dir / "_proc_out.tmp";
    const fs::path err_path = io_dir / "_proc_err.tmp";
    write_file_all(in_path, stdin_data);

    std::vector<std::string> full_args;
    full_args.push_back(GEAI_AGENT_EXE);
    for (const std::string& a : args) {
        full_args.push_back(a);
    }
    std::vector<char*> argv_exec;
    for (std::string& a : full_args) {
        argv_exec.push_back(a.data());
    }
    argv_exec.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid == 0) {
        const int fd_in = ::open(in_path.c_str(), O_RDONLY);
        const int fd_out = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        const int fd_err = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd_in < 0 || fd_out < 0 || fd_err < 0) ::_exit(125);
        if (::dup2(fd_in, STDIN_FILENO) < 0 ||
            ::dup2(fd_out, STDOUT_FILENO) < 0 ||
            ::dup2(fd_err, STDERR_FILENO) < 0) ::_exit(126);
        ::close(fd_in);
        ::close(fd_out);
        ::close(fd_err);
        ::execv(argv_exec[0], argv_exec.data());
        ::_exit(127);
    }
    if (pid > 0) {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(status)) {
            res.exit_code = WEXITSTATUS(status);
        }
        res.stdout_text = read_file_all(out_path);
        res.stderr_text = read_file_all(err_path);
    }

    std::error_code ec;
    fs::remove(in_path, ec);
    fs::remove(out_path, ec);
    fs::remove(err_path, ec);
    return res;
}
#endif

std::string first_line(std::string_view text) {
    const size_t pos = text.find('\n');
    std::string line = (pos == std::string_view::npos) ? std::string(text) : std::string(text.substr(0u, pos));
    while (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    return line;
}

bool parse_json_ok(std::string_view line, bool expected_ok) {
    geai::json::Value doc;
    geai::json::ParseError err;
    if (!geai::json::parse(line, doc, err) || !doc.is_object()) {
        return false;
    }
    const geai::json::Value* ok = doc.find("ok");
    return ok != nullptr && ok->is_bool() && ok->as_bool() == expected_ok;
}

void test_build_game_security_and_direct_exec(const ScopedTempDir& tmp) {
    const fs::path io_dir = tmp.path / "io_build";
    std::error_code ec;
    fs::create_directories(io_dir, ec);

    const fs::path probe_dir = tmp.path / "probe_game";
    const fs::path inc_dir = tmp.path / "inc dir (1)";
    write_file_all(probe_dir / "CMakeLists.txt",
        "cmake_minimum_required(VERSION 3.21)\n"
        "project(probe NONE)\n"
        "message(STATUS \"CMAKE_STDOUT_NOISE_CHECK\")\n"
        "file(WRITE \"${CMAKE_BINARY_DIR}/inc_probe.txt\" \"${GEAI_ENGINE_INCLUDE}\")\n");
    write_file_all(inc_dir / "geai" / "module_api.h", "// stub\n");

    const std::string bad_payloads[] = {
        "foo!bar&calc",
        "foo|bar",
        "foo;bar",
        "foo`bar",
        "foo$bar",
        "foo^bar",
        "foo%COMSPEC%",
        "foo<bar",
        "foo>bar",
        "foo\"bar",
        "foo'bar",
        "-S",
        "--help"
    };

    for (const std::string& bad : bad_payloads) {
        const ProcResult r_dir = run_agent({"build-game", bad}, "", io_dir);
        CHECK(r_dir.exit_code != 0);
        CHECK(parse_json_ok(first_line(r_dir.stdout_text), false));

        const ProcResult r_inc = run_agent(
            {"build-game", probe_dir.string(), "--engine-include", bad}, "", io_dir);
        CHECK(r_inc.exit_code != 0);
        CHECK(parse_json_ok(first_line(r_inc.stdout_text), false));
    }

    // Daemon exec path must enforce the exact same rejection.
    const std::string daemon_in =
        "{\"cmd\":\"exec\",\"args\":[\"build-game\",\"foo!bar&calc\"]}\n"
        "{\"cmd\":\"quit\"}\n";
    const ProcResult r_daemon = run_agent({"daemon"}, daemon_in, io_dir);
    CHECK(r_daemon.exit_code == 0);
    CHECK(parse_json_ok(first_line(r_daemon.stdout_text), false));

    // Happy path with spaces and parentheses in both paths; CMake stdout must stay off JSON stdout.
    const fs::path paren_game = tmp.path / "safe build (1)";
    write_file_all(paren_game / "CMakeLists.txt",
        "cmake_minimum_required(VERSION 3.21)\n"
        "project(probe NONE)\n"
        "message(STATUS \"CMAKE_STDOUT_NOISE_CHECK\")\n"
        "file(WRITE \"${CMAKE_BINARY_DIR}/inc_probe.txt\" \"${GEAI_ENGINE_INCLUDE}\")\n");

    const ProcResult r_ok = run_agent(
        {"build-game", paren_game.string(), "--engine-include", inc_dir.string()}, "", io_dir);
    CHECK(r_ok.exit_code == 0);
    CHECK(parse_json_ok(first_line(r_ok.stdout_text), true));
    // Verify entire stdout is strictly a single JSON document (no leaked cmake stdout).
    CHECK(parse_json_ok(r_ok.stdout_text, true));
    const std::string probed = read_file_all(paren_game / "build" / "inc_probe.txt");
    CHECK(probed == inc_dir.generic_string());
}

void test_package_launcher_injection(const ScopedTempDir& tmp) {
    const fs::path io_dir = tmp.path / "io_pkg";
    const fs::path bad_dll_dir = tmp.path / "bad_dlls";
    std::error_code ec;
    fs::create_directories(io_dir, ec);
    fs::create_directories(bad_dll_dir, ec);

    const std::string bad_names[] = {
        "evil&calc.dll",
        "evil%COMSPEC%.dll",
        "evil!PATH!.dll",
        "evil^cmd.dll",
        "evil(1).dll",
        "evil'test.dll",
        "evil name.dll",
        "..bad.dll",
        "evil$x.dll",
        "evil;x.dll",
        "-evil.dll",
        ".hidden.dll"
    };

    const fs::path src_dll(GEAI_APEX_DLL);
    for (size_t i = 0u; i < sizeof(bad_names) / sizeof(bad_names[0]); ++i) {
        const fs::path dst_dll = bad_dll_dir / bad_names[i];
        ec.clear();
        fs::copy_file(src_dll, dst_dll, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            // Skip only if the host filesystem itself rejects creating the filename.
            continue;
        }
        const fs::path out_dir = tmp.path / ("pkg_reject_" + std::to_string(i));
        const ProcResult r = run_agent(
            {"package", dst_dll.string(), "--out", out_dir.string(), "--name", "sec_pkg"},
            "", io_dir);
        CHECK(r.exit_code != 0);
        CHECK(parse_json_ok(first_line(r.stdout_text), false));
        ec.clear();
        CHECK(!fs::exists(out_dir, ec));
    }

    // Happy path
    const fs::path safe_out = tmp.path / "pkg_safe_out";
    const ProcResult r_ok = run_agent(
        {"package", src_dll.string(), "--out", safe_out.string(), "--name", "apex_sec_test"},
        "", io_dir);
    CHECK(r_ok.exit_code == 0);
    CHECK(parse_json_ok(first_line(r_ok.stdout_text), true));
    const fs::path bat_path = safe_out / "play.bat";
    const fs::path vbs_path = safe_out / "play_silent.vbs";
    CHECK(fs::exists(bat_path, ec));
    CHECK(fs::exists(vbs_path, ec));
    const std::string bat = read_file_all(bat_path);
    const std::string vbs = read_file_all(vbs_path);
    const std::string expected_dll = src_dll.filename().string();
    const std::string expected_runner = fs::path(GEAI_AGENT_EXE).filename().string();
    CHECK(bat.find(expected_runner) != std::string::npos);
    CHECK(bat.find(expected_dll) != std::string::npos);
    CHECK(vbs.find(expected_runner) != std::string::npos);
    CHECK(vbs.find(expected_dll) != std::string::npos);
}

void test_new_game_security_and_rollback(const ScopedTempDir& tmp) {
    const fs::path io_dir = tmp.path / "io_new_game";
    std::error_code ec;
    fs::create_directories(io_dir, ec);

    const std::string pid_str = std::to_string(current_pid());
    const fs::path cwd = fs::current_path(ec);
    const fs::path outside_abs = cwd.parent_path() / ("geai_sec_abs_escape_" + pid_str);
    const fs::path sibling_prefix = fs::path(cwd.string() + "_evil_" + pid_str) / "game";
    const std::string rel_escape_name = "geai_sec_rel_escape_" + pid_str;
    const fs::path rel_escape_abs = cwd.parent_path() / rel_escape_name;

    const std::vector<std::string> bad_dirs = {
        "../" + rel_escape_name,
        "sub/../../" + rel_escape_name,
        outside_abs.string(),
        sibling_prefix.string(),
        "\\\\localhost\\c$\\geai_sec_unc_" + pid_str,
        "sub/CON",
        "sub/nul.txt/game",
        "sub/bad.",
        "sub/bad ",
        "."
    };

    for (const std::string& bad : bad_dirs) {
        const ProcResult r = run_agent(
            {"new-game", bad, "--name", "sec_bad", "--template", "topdown"}, "", io_dir);
        CHECK(r.exit_code != 0);
        CHECK(parse_json_ok(first_line(r.stdout_text), false));
    }
    CHECK(!fs::exists(outside_abs, ec));
    CHECK(!fs::exists(sibling_prefix.parent_path(), ec));
    CHECK(!fs::exists(rel_escape_abs, ec));
    CHECK(!fs::exists(cwd / "sub", ec));

    // Daemon exec path must also reject traversal.
    const std::string daemon_rel = "../geai_sec_daemon_esc_" + pid_str;
    const std::string daemon_in =
        "{\"cmd\":\"exec\",\"args\":[\"new-game\",\"" + daemon_rel + "\",\"--name\",\"esc\"]}\n"
        "{\"cmd\":\"quit\"}\n";
    const ProcResult r_daemon = run_agent({"daemon"}, daemon_in, io_dir);
    CHECK(r_daemon.exit_code == 0);
    CHECK(parse_json_ok(first_line(r_daemon.stdout_text), false));
    CHECK(!fs::exists(cwd.parent_path() / ("geai_sec_daemon_esc_" + pid_str), ec));

    // Atomic rollback: pre-create the 7th file (input_map.json) and verify nothing else is created.
    const fs::path rb_dir = tmp.path / "rollback_dir";
    const fs::path sentinel_path = rb_dir / "input_map.json";
    write_file_all(sentinel_path, "SENTINEL_KEEP");
    const ProcResult r_rb = run_agent(
        {"new-game", rb_dir.string(), "--name", "rb_game", "--template", "topdown"}, "", io_dir);
    CHECK(r_rb.exit_code != 0);
    CHECK(parse_json_ok(first_line(r_rb.stdout_text), false));
    CHECK(read_file_all(sentinel_path) == "SENTINEL_KEEP");
    CHECK(!fs::exists(rb_dir / "style.json", ec));
    CHECK(!fs::exists(rb_dir / "rb_game_state.hpp", ec));
    CHECK(!fs::exists(rb_dir / "rb_game_module.cpp", ec));
    CHECK(!fs::exists(rb_dir / "smoke.scenario.json", ec));
    CHECK(!fs::exists(rb_dir / "CMakeLists.txt", ec));
    CHECK(!fs::exists(rb_dir / "manifests", ec));
    CHECK(!fs::exists(rb_dir / "systems", ec));
    CHECK(!fs::exists(rb_dir / "assets", ec));

    // Happy path 1: relative path inside CWD.
    const fs::path rel_game = tmp.path.filename() / "safe_rel_game";
    const ProcResult r_rel = run_agent(
        {"new-game", rel_game.string(), "--name", "safe_rel", "--template", "topdown"}, "", io_dir);
    CHECK(r_rel.exit_code == 0);
    CHECK(parse_json_ok(first_line(r_rel.stdout_text), true));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "style.json", ec));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "safe_rel_state.hpp", ec));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "safe_rel_module.cpp", ec));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "manifests" / "core_loop.manifest.json", ec));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "smoke.scenario.json", ec));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "CMakeLists.txt", ec));
    CHECK(fs::exists(tmp.path / "safe_rel_game" / "input_map.json", ec));

    // Happy path 2: absolute path strictly inside CWD.
    const fs::path abs_game = tmp.path / "safe_abs_game";
    const ProcResult r_abs = run_agent(
        {"new-game", abs_game.string(), "--name", "safe_abs", "--template", "fps3d"}, "", io_dir);
    CHECK(r_abs.exit_code == 0);
    CHECK(parse_json_ok(first_line(r_abs.stdout_text), true));
    CHECK(fs::exists(abs_game / "style.json", ec));
    CHECK(fs::exists(abs_game / "safe_abs_state.hpp", ec));
    CHECK(fs::exists(abs_game / "safe_abs_module.cpp", ec));
    CHECK(fs::exists(abs_game / "manifests" / "core_loop.manifest.json", ec));
    CHECK(fs::exists(abs_game / "smoke.scenario.json", ec));
    CHECK(fs::exists(abs_game / "CMakeLists.txt", ec));
    CHECK(fs::exists(abs_game / "input_map.json", ec));
}

}  // namespace

int main() {
    ScopedTempDir tmp("tmp_agent_cli_sec_" + std::to_string(current_pid()));
    test_build_game_security_and_direct_exec(tmp);
    test_package_launcher_injection(tmp);
    test_new_game_security_and_rollback(tmp);
    return ::test::finish("test_agent_cli_security");
}
