#include "agent/agent_common.hpp"

#include <string>
#include <string_view>

#if defined(_WIN32)
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001u;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

int main(int argc, char** argv) {
    using namespace geai::agent;

    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }
    if (cmd == "capabilities") {
        return cmd_capabilities();
    }
    if (cmd == "style-init") {
        return cmd_style_init(argc, argv);
    }
    if (cmd == "asset-gen") {
        return cmd_asset_gen(argc, argv);
    }
    if (cmd == "asset-gen-3d") {
        return cmd_asset_gen_3d(argc, argv);
    }
    if (cmd == "sfx-gen") {
        return cmd_sfx_gen(argc, argv);
    }
    if (cmd == "audit-visual") {
        return cmd_audit_visual(argc, argv);
    }
    if (cmd == "new-game") {
        return cmd_new_game(argc, argv);
    }
    if (cmd == "build-game") {
        return cmd_build_game(argc, argv);
    }
    if (cmd == "scene-validate") {
        return cmd_scene_validate(argc, argv);
    }
    if (cmd == "scene-patch") {
        return cmd_scene_patch(argc, argv);
    }
    if (cmd == "asset-verify") {
        return cmd_asset_verify(argc, argv);
    }
    if (cmd == "asset-cook") {
        return cmd_asset_cook(argc, argv);
    }
    if (cmd == "asset-cook-3d") {
        return cmd_asset_cook_3d(argc, argv);
    }
    if (cmd == "qa-gate") {
        return cmd_qa_gate(argc, argv);
    }
    if (cmd == "package") {
        return cmd_package(argc, argv);
    }
    if (cmd == "input-validate") {
        return cmd_input_validate(argc, argv);
    }
    if (cmd == "level-validate") {
        return cmd_level_validate(argc, argv);
    }
    if (cmd == "level3d-validate") {
        return cmd_level3d_validate(argc, argv);
    }
    if (cmd == "level3d-preview") {
        return cmd_level3d_preview(argc, argv);
    }
    if (cmd == "level3d-patch") {
        return cmd_level3d_patch(argc, argv);
    }
    if (cmd == "vfx-init") {
        return cmd_vfx_init(argc, argv);
    }
    if (cmd == "vfx-validate") {
        return cmd_vfx_validate(argc, argv);
    }
    if (cmd == "vfx-preview") {
        return cmd_vfx_preview(argc, argv);
    }
    if (cmd == "mat-init") {
        return cmd_mat_init(argc, argv);
    }
    if (cmd == "mat-validate") {
        return cmd_mat_validate(argc, argv);
    }
    if (cmd == "mat-preview") {
        return cmd_mat_preview(argc, argv);
    }
    if (cmd == "fx-init") {
        return cmd_fx_init(argc, argv);
    }
    if (cmd == "fx-validate") {
        return cmd_fx_validate(argc, argv);
    }
    if (cmd == "fx-preview") {
        return cmd_fx_preview(argc, argv);
    }
    if (cmd == "test-scenario") {
        return cmd_test_scenario(argc, argv);
    }
    if (cmd == "playtest-bot") {
        return cmd_playtest_bot(argc, argv);
    }
    if (cmd == "verify-conflicts") {
        return cmd_verify_conflicts(argc, argv);
    }
    if (cmd == "module-run") {
        return cmd_module_run(argc, argv);
    }
    if (cmd == "render-3d-demo") {
        return cmd_render_3d_demo(argc, argv);
    }
    if (cmd == "check-shader") {
        return cmd_check_shader(argc, argv);
    }
    if (cmd == "diff-png") {
        return cmd_diff_png(argc, argv);
    }
    if (cmd == "inspect-dll") {
        return cmd_inspect_dll(argc, argv);
    }
    if (cmd == "benchmark") {
        return cmd_benchmark(argc, argv);
    }
    if (cmd == "scaffold") {
        return cmd_scaffold(argc, argv);
    }
    if (cmd == "context-dump") {
        return cmd_context_dump(argc, argv);
    }
    if (cmd == "daemon") {
        return cmd_daemon(argc, argv);
    }

    print_json_error("Unknown command: " + std::string(cmd));
    return 1;
}
