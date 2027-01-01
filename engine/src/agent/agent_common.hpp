#pragma once

#include "geai/module_api.h"
#include "geai/style.hpp"
#include "geai/types.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace geai::sequencer {
struct ScriptedStep;
}  // namespace geai::sequencer

namespace geai::agent {

struct FrameCaptureBuffer;

namespace fs = std::filesystem;

constexpr usize kModulePersistentBytes  = 1024ULL * 1024ULL;          // 1 MiB per DLL
constexpr u32   kMaxTicks               = 10'000'000u;
constexpr u32   kMaxWavTicks            = 60u * 600u;                 // 10 minutes at 60 Hz
constexpr u32   kMaxDimension           = 8192u;
constexpr u32   kMaxFrames              = 256u;
constexpr usize kMaxTextFileBytes       = 32ULL * 1024ULL * 1024ULL;  // 32 MiB
constexpr usize kMaxInputRecordsBytes   = 64ULL * 1024ULL * 1024ULL;  // 64 MiB
constexpr usize kMaxFrameQuads          = 65536u;
constexpr usize kMaxFrameMeshes3D       = 65536u;
constexpr usize kMaxFrameDebugBoxes     = 65536u;
constexpr usize kMaxFrameTexts          = 65536u;
constexpr usize kMaxFrameLights         = 1024u;
constexpr usize kMaxIdentifierLen       = 64u;

// Formatting & Parsing Helpers
std::string json_escape(std::string_view input);
std::string cpp_string_escape(std::string_view input);
std::string format_hex_u64(u64 value);
std::string format_double(double value);
void print_json_error(std::string_view message);

bool parse_u32_arg(const char* text, u32& out_value);
bool parse_u64_arg(const char* text, u64& out_value);
bool parse_double_arg(const char* text, double& out_value);

bool read_text_file(const std::string& path, std::string& out_text, std::string& out_error);
bool write_text_file_exclusive(const fs::path& path, const std::string& text, std::string& out_error);

bool is_windows_reserved_name(std::string_view name) noexcept;
bool is_safe_identifier(std::string_view name) noexcept;
bool is_safe_relative_path(std::string_view path) noexcept;
bool is_safe_launcher_filename(std::string_view name) noexcept;
bool is_safe_workspace_dir_path(std::string_view path, std::string& out_error);
std::string normalize_slashes(std::string path);

// Binary Input Recording / Replay
constexpr char kInputRecordMagic[8] = {'G', 'E', 'A', 'I', 'I', 'N', 'P', '1'};

#pragma pack(push, 1)
struct GeaiInputRecord {
    u64 tick = 0u;
    u32 buttons = 0u;
    u32 mouse_buttons = 0u;
    f32 mouse_world_x = 0.0f;
    f32 mouse_world_y = 0.0f;
};
#pragma pack(pop)
static_assert(sizeof(GeaiInputRecord) == 24, "GeaiInputRecord must be 24 bytes");

bool write_input_records(const std::string& path,
                         const std::vector<GeaiInputRecord>& records,
                         std::string& out_error);

bool read_input_records(const std::string& path,
                        std::vector<GeaiInputRecord>& out_records,
                        std::string& out_error);

bool load_style_arg(std::string_view spec,
                    geai::style::StyleProfile& out,
                    std::string& out_error);

void apply_scenario_tick_inputs(FrameCaptureBuffer& capture,
                                GeaiHostContext& ctx,
                                u32 t,
                                const std::vector<geai::sequencer::ScriptedStep>* steps) noexcept;

bool run_determinism_check(const std::vector<std::string>& dll_paths,
                           u32 ticks,
                           const std::vector<GeaiInputRecord>& inputs,
                           const GeaiArtStyle* art_style,
                           u64 expected_hash,
                           std::string& out_error,
                           const std::vector<geai::sequencer::ScriptedStep>* steps = nullptr);

void print_usage();

// CLI Subcommand Entry Points
int cmd_capabilities();
int cmd_style_init(int argc, char** argv);
int cmd_asset_gen(int argc, char** argv);
int cmd_asset_gen_3d(int argc, char** argv);
int cmd_sfx_gen(int argc, char** argv);
int cmd_audit_visual(int argc, char** argv);
int cmd_new_game(int argc, char** argv);
int cmd_build_game(int argc, char** argv);
int cmd_scene_validate(int argc, char** argv);
int cmd_scene_patch(int argc, char** argv);
int cmd_asset_verify(int argc, char** argv);
int cmd_asset_cook(int argc, char** argv);
int cmd_asset_cook_3d(int argc, char** argv);
int cmd_qa_gate(int argc, char** argv);
int cmd_package(int argc, char** argv);
int cmd_input_validate(int argc, char** argv);
int cmd_level_validate(int argc, char** argv);
int cmd_level3d_validate(int argc, char** argv);
int cmd_level3d_preview(int argc, char** argv);
int cmd_level3d_patch(int argc, char** argv);
int cmd_vfx_init(int argc, char** argv);
int cmd_vfx_validate(int argc, char** argv);
int cmd_vfx_preview(int argc, char** argv);
int cmd_mat_init(int argc, char** argv);
int cmd_mat_validate(int argc, char** argv);
int cmd_mat_preview(int argc, char** argv);
int cmd_fx_init(int argc, char** argv);
int cmd_fx_validate(int argc, char** argv);
int cmd_fx_preview(int argc, char** argv);
int cmd_test_scenario(int argc, char** argv);
int cmd_playtest_bot(int argc, char** argv);
int cmd_verify_conflicts(int argc, char** argv);
int cmd_module_run(int argc, char** argv);
int cmd_render_3d_demo(int argc, char** argv);
int cmd_check_shader(int argc, char** argv);
int cmd_diff_png(int argc, char** argv);
int cmd_inspect_dll(int argc, char** argv);
int cmd_benchmark(int argc, char** argv);
int cmd_scaffold(int argc, char** argv);
int cmd_context_dump(int argc, char** argv);
int cmd_daemon(int argc, char** argv);

}  // namespace geai::agent
