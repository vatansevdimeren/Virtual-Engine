#include "agent/agent_common.hpp"

#include "geai/json.hpp"

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

int dispatch_daemon_subcommand(int argc, char** argv) {
    if (argc < 2) {
        print_json_error("daemon exec requires at least one subcommand argument");
        return 1;
    }
    const std::string_view sub = argv[1];
    if (sub == "capabilities") return cmd_capabilities();
    if (sub == "style-init") return cmd_style_init(argc, argv);
    if (sub == "asset-gen") return cmd_asset_gen(argc, argv);
    if (sub == "audit-visual") return cmd_audit_visual(argc, argv);
    if (sub == "new-game") return cmd_new_game(argc, argv);
    if (sub == "scene-validate") return cmd_scene_validate(argc, argv);
    if (sub == "scene-patch") return cmd_scene_patch(argc, argv);
    if (sub == "asset-verify") return cmd_asset_verify(argc, argv);
    if (sub == "asset-cook") return cmd_asset_cook(argc, argv);
    if (sub == "asset-cook-3d") return cmd_asset_cook_3d(argc, argv);
    if (sub == "qa-gate") return cmd_qa_gate(argc, argv);
    if (sub == "package") return cmd_package(argc, argv);
    if (sub == "input-validate") return cmd_input_validate(argc, argv);
    if (sub == "level-validate") return cmd_level_validate(argc, argv);
    if (sub == "test-scenario") return cmd_test_scenario(argc, argv);
    if (sub == "playtest-bot") return cmd_playtest_bot(argc, argv);
    if (sub == "verify-conflicts") return cmd_verify_conflicts(argc, argv);
    if (sub == "module-run") return cmd_module_run(argc, argv);
    if (sub == "render-3d-demo") return cmd_render_3d_demo(argc, argv);
    if (sub == "check-shader") return cmd_check_shader(argc, argv);
    if (sub == "diff-png") return cmd_diff_png(argc, argv);
    if (sub == "inspect-dll") return cmd_inspect_dll(argc, argv);
    if (sub == "benchmark") return cmd_benchmark(argc, argv);
    if (sub == "scaffold") return cmd_scaffold(argc, argv);
    if (sub == "context-dump") return cmd_context_dump(argc, argv);
    print_json_error("Unknown daemon subcommand: " + std::string(sub));
    return 1;
}

}  // namespace

// ============================================================================
// Command: daemon (Persistent Newline-Delimited JSON-RPC over stdin/stdout)
// ============================================================================

int cmd_daemon(int /*argc*/, char** argv) {
    std::string line;
    const std::string prog_name = (argv != nullptr && argv[0] != nullptr) ? std::string(argv[0]) : "geai_agent";

    while (std::getline(std::cin, line)) {
        // Trim whitespace
        usize start = 0u;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t' || line[start] == '\r')) {
            ++start;
        }
        usize end = line.size();
        while (end > start && (line[end - 1u] == ' ' || line[end - 1u] == '\t' || line[end - 1u] == '\r')) {
            --end;
        }
        if (start == end) {
            continue;
        }
        const std::string_view trimmed(line.data() + start, end - start);

        geai::json::Value req;
        geai::json::ParseError perr{};
        if (!geai::json::parse(trimmed, req, perr) || !req.is_object()) {
            std::cout << "{\"ok\":false,\"error\":\"Invalid JSON request: "
                      << json_escape(perr.message) << "\"}\n" << std::flush;
            continue;
        }

        const geai::json::Value* cmd_val = req.find("cmd");
        if (cmd_val == nullptr || !cmd_val->is_string() || cmd_val->as_string().empty()) {
            std::cout << "{\"ok\":false,\"error\":\"Missing or invalid 'cmd' string\"}\n" << std::flush;
            continue;
        }
        const std::string_view cmd = cmd_val->as_string();
        if (cmd == "ping") {
            std::cout << "{\"ok\":true,\"pong\":true,\"version\":\"6.0.0\"}\n" << std::flush;
            continue;
        }
        if (cmd == "quit" || cmd == "exit") {
            std::cout << "{\"ok\":true,\"bye\":true}\n" << std::flush;
            return 0;
        }
        if (cmd == "capabilities") {
            (void)cmd_capabilities();
            std::cout << std::flush;
            continue;
        }

        // Support either {"cmd":"exec","args":["verify-conflicts",...]} or {"cmd":"verify-conflicts","args":[...]}
        std::vector<std::string> storage;
        storage.push_back(prog_name);
        if (cmd != "exec") {
            storage.emplace_back(cmd);
        }
        bool args_ok = true;
        if (const geai::json::Value* args = req.find("args"); args != nullptr) {
            if (!args->is_array()) {
                std::cout << "{\"ok\":false,\"error\":\"Field 'args' must be an array\"}\n" << std::flush;
                continue;
            }
            for (usize i = 0u; i < args->size(); ++i) {
                const auto& item = (*args)[i];
                if (item.is_string()) {
                    storage.emplace_back(item.as_string());
                } else if (item.is_number()) {
                    std::string num_str;
                    geai::json::append_number(num_str, item.as_number());
                    storage.emplace_back(std::move(num_str));
                } else if (item.is_bool()) {
                    storage.emplace_back(item.as_bool() ? "true" : "false");
                } else {
                    std::cout << "{\"ok\":false,\"error\":\"Invalid argument type in 'args' at index "
                              << i << " (must be string, number, or bool)\"}\n" << std::flush;
                    args_ok = false;
                    break;
                }
            }
        }
        if (!args_ok) {
            continue;
        }

        std::vector<char*> c_argv;
        c_argv.reserve(storage.size() + 1u);
        for (auto& s : storage) {
            c_argv.push_back(s.data());
        }
        c_argv.push_back(nullptr);
        (void)dispatch_daemon_subcommand(static_cast<int>(c_argv.size() - 1u), c_argv.data());
        std::cout << std::flush;
    }

    return 0;
}

}  // namespace geai::agent
