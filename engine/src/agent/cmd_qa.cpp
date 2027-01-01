#include "agent/agent_common.hpp"
#include "agent/host_bridge.hpp"

#include "geai/anti_slop.hpp"
#include "geai/conflict_checker.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/image.hpp"
#include "geai/input_map.hpp"
#include "geai/json.hpp"
#include "geai/level_kit.hpp"
#include "geai/module_host.hpp"
#include "geai/picture.hpp"
#include "geai/scene.hpp"
#include "geai/sequencer_qa.hpp"
#include "geai/style.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

std::string mermaid_safe_id(std::string_view name) {
    std::string id = "sys_";
    id.reserve(name.size() + 4);
    for (unsigned char ch : name) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_') {
            id.push_back(static_cast<char>(ch));
        } else {
            id.push_back('_');
        }
    }
    return id;
}

std::string mermaid_escape_label(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 4);
    for (unsigned char ch : input) {
        if (ch == '"') {
            out += "&quot;";
        } else if (ch == '\r' || ch == '\n') {
            out.push_back(' ');
        } else if (ch >= 0x20u) {
            out.push_back(static_cast<char>(ch));
        }
    }
    return out;
}

void print_mermaid_dag(const std::vector<geai::conflict::AgentSystemSpec>& specs,
                       const geai::conflict::ConflictReport& report) {
    std::cout << "flowchart LR\n";
    for (const auto& s : specs) {
        const std::string id = mermaid_safe_id(s.name);
        std::cout << "  " << id << "[\"" << mermaid_escape_label(s.name) << " ("
                  << geai::conflict::phase_name(s.phase) << ")\"]\n";
    }
    for (const auto& s : specs) {
        const std::string dst = mermaid_safe_id(s.name);
        for (const auto& dep : s.after) {
            std::cout << "  " << mermaid_safe_id(dep) << " --> " << dst << '\n';
        }
    }
    for (const auto& ev : report.event_edges) {
        std::cout << "  " << mermaid_safe_id(ev.publisher)
                  << " -. \"" << mermaid_escape_label(ev.event_name) << "\" .-> "
                  << mermaid_safe_id(ev.subscriber) << '\n';
    }
}

struct ScenarioExtendedInput {
    bool has_mouse_x = false;
    f32 mouse_x = 0.0f;
    bool has_mouse_y = false;
    f32 mouse_y = 0.0f;
    u32 mouse_buttons = 0u;
    bool has_keys = false;
    std::vector<u8> keys;
};

bool resolve_scenario_vk(const geai::json::Value& v, u8& out_vk) noexcept {
    if (v.is_number()) {
        const f64 n = v.as_number();
        if (!std::isfinite(n) || std::floor(n) != n || n < 0.0 || n > 255.0) {
            return false;
        }
        out_vk = static_cast<u8>(n);
        return true;
    }
    if (!v.is_string()) {
        return false;
    }
    const std::string& raw = v.as_string();
    if (raw.empty()) {
        return false;
    }
    std::string up;
    up.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (ch >= 'a' && ch <= 'z') {
            up.push_back(static_cast<char>(ch - ('a' - 'A')));
        } else {
            up.push_back(static_cast<char>(ch));
        }
    }
    if (up.size() == 1u) {
        const unsigned char c = static_cast<unsigned char>(up[0]);
        if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
            out_vk = static_cast<u8>(c);
            return true;
        }
        return false;
    }
    if (up == "SPACE") { out_vk = 0x20u; return true; }
    if (up == "ENTER" || up == "RETURN") { out_vk = 0x0Du; return true; }
    if (up == "ESC" || up == "ESCAPE") { out_vk = 0x1Bu; return true; }
    if (up == "SHIFT") { out_vk = 0x10u; return true; }
    if (up == "CTRL" || up == "CONTROL") { out_vk = 0x11u; return true; }
    if (up == "LEFT") { out_vk = 0x25u; return true; }
    if (up == "UP") { out_vk = 0x26u; return true; }
    if (up == "RIGHT") { out_vk = 0x27u; return true; }
    if (up == "DOWN") { out_vk = 0x28u; return true; }
    return false;
}

void parse_scenario_extended_inputs(std::string_view scen_text,
                                    u32 ticks,
                                    std::vector<ScenarioExtendedInput>& out_ext) {
    out_ext.assign(ticks, ScenarioExtendedInput{});
    geai::json::Value root;
    geai::json::ParseError perr{};
    if (!geai::json::parse(scen_text, root, perr) || !root.is_object()) {
        return;
    }
    const geai::json::Value* steps = root.find("inputs");
    if (!steps || !steps->is_array()) {
        return;
    }
    for (usize i = 0u; i < steps->size(); ++i) {
        const geai::json::Value& sv = (*steps)[i];
        if (!sv.is_object()) continue;
        const geai::json::Value* st_v = sv.find("start_tick");
        const geai::json::Value* en_v = sv.find("end_tick");
        const u32 start_tick = (st_v && st_v->is_number())
                                   ? static_cast<u32>(std::max(0.0, st_v->as_number()))
                                   : 0u;
        const u32 end_tick = (en_v && en_v->is_number())
                                 ? static_cast<u32>(std::max(0.0, en_v->as_number()))
                                 : start_tick;

        bool has_mx = false;
        f32 mx = 0.0f;
        if (const geai::json::Value* v = sv.find("mouse_x"); v && v->is_number() && std::isfinite(v->as_number())) {
            has_mx = true;
            mx = static_cast<f32>(v->as_number());
        }
        bool has_my = false;
        f32 my = 0.0f;
        if (const geai::json::Value* v = sv.find("mouse_y"); v && v->is_number() && std::isfinite(v->as_number())) {
            has_my = true;
            my = static_cast<f32>(v->as_number());
        }
        u32 mb = 0u;
        if (const geai::json::Value* v = sv.find("mouse_buttons"); v && v->is_number() && std::isfinite(v->as_number()) && v->as_number() >= 0.0) {
            mb |= static_cast<u32>(v->as_number());
        }
        if (const geai::json::Value* v = sv.find("lmb"); v && v->is_bool() && v->as_bool()) {
            mb |= GEAI_MOUSE_LMB;
        }
        if (const geai::json::Value* v = sv.find("rmb"); v && v->is_bool() && v->as_bool()) {
            mb |= GEAI_MOUSE_RMB;
        }
        if (const geai::json::Value* v = sv.find("mmb"); v && v->is_bool() && v->as_bool()) {
            mb |= GEAI_MOUSE_MMB;
        }
        bool has_keys = false;
        std::vector<u8> step_keys;
        if (const geai::json::Value* kv = sv.find("keys"); kv && kv->is_array()) {
            has_keys = true;
            for (usize ki = 0u; ki < kv->size(); ++ki) {
                u8 vk = 0u;
                if (resolve_scenario_vk((*kv)[ki], vk)) {
                    step_keys.push_back(vk);
                }
            }
        }

        if (start_tick >= ticks) continue;
        const u32 clamped_end = std::min(end_tick, ticks - 1u);
        for (u32 t = start_tick; t <= clamped_end; ++t) {
            if (has_mx) {
                out_ext[t].has_mouse_x = true;
                out_ext[t].mouse_x = mx;
            }
            if (has_my) {
                out_ext[t].has_mouse_y = true;
                out_ext[t].mouse_y = my;
            }
            out_ext[t].mouse_buttons |= mb;
            if (has_keys) {
                out_ext[t].has_keys = true;
                out_ext[t].keys.insert(out_ext[t].keys.end(), step_keys.begin(), step_keys.end());
            }
        }
    }
}

void apply_scenario_tick_inputs(GeaiHostContext& ctx,
                                FrameCaptureBuffer& capture,
                                const GeaiInputRecord& rec,
                                const ScenarioExtendedInput& ext,
                                u8 (&prev_keys)[256],
                                u32 width,
                                u32 height) noexcept {
    ctx.prev_buttons = ctx.buttons;
    ctx.buttons = rec.buttons;
    ctx.mouse_buttons = rec.mouse_buttons;
    if (ext.has_mouse_x) {
        ctx.mouse_x = ext.mouse_x;
    }
    if (ext.has_mouse_y) {
        ctx.mouse_y = ext.mouse_y;
    }
    ctx.mouse_world_x = rec.mouse_world_x;
    ctx.mouse_world_y = rec.mouse_world_y;
    ctx.tick = rec.tick;
    ctx.dt = 1.0f / 60.0f;

    sync_input_state_from_buttons(capture, ctx.buttons, ctx.prev_buttons);
    u8 next_keys[256]{};
    next_keys['W'] = capture.input_state.keys['W'];
    next_keys['S'] = capture.input_state.keys['S'];
    next_keys['A'] = capture.input_state.keys['A'];
    next_keys['D'] = capture.input_state.keys['D'];
    next_keys['E'] = capture.input_state.keys['E'];
    next_keys[0x20u] = capture.input_state.keys[0x20u];
    next_keys[0x10u] = capture.input_state.keys[0x10u];
    if (ext.has_keys) {
        for (u8 vk : ext.keys) {
            next_keys[vk] = 1u;
        }
    }
    for (usize vk = 0u; vk < 256u; ++vk) {
        const u8 now = next_keys[vk];
        const u8 was = prev_keys[vk];
        capture.input_state.keys[vk] = now;
        capture.input_state.keys_pressed[vk] = (now != 0u && was == 0u) ? 1u : 0u;
        prev_keys[vk] = now;
    }

    capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
    capture.ui_mouse_x = (width > 0u) ? (ctx.mouse_x * 640.0f / static_cast<f32>(width)) : ctx.mouse_x;
    capture.ui_mouse_y = (height > 0u) ? (ctx.mouse_y * 360.0f / static_cast<f32>(height)) : ctx.mouse_y;
    capture.ui_mouse_buttons = ctx.mouse_buttons;
    capture.ui_buttons_mask = ctx.buttons;
    if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
        capture.ui_active_slider_id = 0u;
    }
}

void emit_anomaly_details_json(const FrameCaptureBuffer& capture) {
    if (capture.anomaly_log.empty()) {
        return;
    }
    std::cout << ",\"anomaly_details\":[";
    for (usize i = 0u; i < capture.anomaly_log.size(); ++i) {
        if (i > 0u) std::cout << ',';
        const auto& ae = capture.anomaly_log[i];
        std::cout << "{\"tick\":" << ae.tick
                  << ",\"callback\":\"" << json_escape(ae.callback) << "\""
                  << ",\"reason\":\"" << json_escape(ae.reason) << "\"}";
    }
    std::cout << "]";
}

}  // namespace

int cmd_verify_conflicts(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <manifest_dir>");
        return 1;
    }

    const std::string dir = argv[2];
    bool check_files = false;
    bool mermaid = false;
    std::string repo_root = ".";

    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--check-files") {
            check_files = true;
        } else if (arg == "--mermaid") {
            mermaid = true;
        } else if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::vector<geai::conflict::AgentSystemSpec> specs;
    std::string err;
    if (!geai::conflict::load_manifest_directory(dir, specs, err)) {
        print_json_error(err);
        return 1;
    }

    geai::conflict::ConflictReport report = geai::conflict::analyze_systems(specs);
    if (check_files) {
        geai::conflict::verify_owned_files_exist(specs, repo_root, report);
    }

    if (mermaid) {
        print_mermaid_dag(specs, report);
    } else {
        std::cout << report.to_json() << '\n';
    }
    return report.ok ? 0 : 1;
}

// Command 4: check-shader
// ============================================================================

int cmd_check_shader(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <hlsl_file>");
        return 1;
    }

    const std::string hlsl_path = argv[2];
    std::string entry = "main";
    std::string profile = "ps_5_0";

    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--entry" && i + 1 < argc) {
            entry = argv[++i];
        } else if (arg == "--profile" && i + 1 < argc) {
            profile = argv[++i];
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::string source;
    std::string err;
    if (!read_text_file(hlsl_path, source, err)) {
        print_json_error(err);
        return 1;
    }

    if (!geai::gpu::Dx11Renderer::validate_hlsl_source(source, entry, profile, err)) {
        std::cout << "{\"ok\":false"
                  << ",\"file\":\"" << json_escape(hlsl_path) << "\""
                  << ",\"entry\":\"" << json_escape(entry) << "\""
                  << ",\"profile\":\"" << json_escape(profile) << "\""
                  << ",\"error\":\"" << json_escape(err) << "\""
                  << "}\n";
        return 1;
    }

    std::cout << "{\"ok\":true"
              << ",\"file\":\"" << json_escape(hlsl_path) << "\""
              << ",\"entry\":\"" << json_escape(entry) << "\""
              << ",\"profile\":\"" << json_escape(profile) << "\""
              << "}\n";
    return 0;
}

// ============================================================================
// Command 5: diff-png (Vision-QA Visual Regression Diff)
// ============================================================================

int cmd_diff_png(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: diff-png <a.png> <b.png> [--out diff.png] [--threshold T]");
        return 1;
    }

    const std::string path_a = argv[2];
    const std::string path_b = argv[3];
    if (path_a.rfind("--", 0u) == 0u || path_b.rfind("--", 0u) == 0u) {
        print_json_error("Usage: diff-png <a.png> <b.png> [--out diff.png] [--threshold T]");
        return 1;
    }
    std::string out_diff_path;
    double threshold = 0.0;

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_diff_path = argv[++i];
        } else if (arg == "--threshold" && i + 1 < argc) {
            if (!parse_double_arg(argv[++i], threshold) || threshold < 0.0) {
                print_json_error("Invalid --threshold value (must be >= 0.0)");
                return 1;
            }
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    geai::platform::Picture pic_a{};
    geai::platform::Picture pic_b{};
    if (!geai::platform::load_picture(path_a, pic_a)) {
        print_json_error("Failed to load PNG: " + path_a);
        return 1;
    }
    if (!geai::platform::load_picture(path_b, pic_b)) {
        print_json_error("Failed to load PNG: " + path_b);
        return 1;
    }
    if (pic_a.width == 0u || pic_a.height == 0u ||
        pic_a.width != pic_b.width || pic_a.height != pic_b.height) {
        print_json_error("Image dimensions mismatch: " +
                         std::to_string(pic_a.width) + "x" + std::to_string(pic_a.height) +
                         " vs " +
                         std::to_string(pic_b.width) + "x" + std::to_string(pic_b.height));
        return 1;
    }

    const u32 w = pic_a.width;
    const u32 h = pic_a.height;
    const u64 pixel_count_u64 = static_cast<u64>(w) * static_cast<u64>(h);
    if (pixel_count_u64 == 0u || pixel_count_u64 > (static_cast<u64>(SIZE_MAX) / 4u)) {
        print_json_error("Image dimensions overflow pixel buffer size");
        return 1;
    }
    const usize pixel_count = static_cast<usize>(pixel_count_u64);
    if (pic_a.rgba.size() < pixel_count * 4u || pic_b.rgba.size() < pixel_count * 4u) {
        print_json_error("Image pixel buffer is truncated");
        return 1;
    }
    std::vector<u8> diff_rgb;
    if (!out_diff_path.empty()) {
        diff_rgb.resize(pixel_count * 3u);
    }

    u64 diff_pixels = 0u;
    u32 max_channel_diff = 0u;
    double sum_abs = 0.0;
    double sum_sq = 0.0;

    for (usize i = 0u; i < pixel_count; ++i) {
        const usize src = i * 4u;
        const int dr = std::abs(static_cast<int>(pic_a.rgba[src + 0u]) - static_cast<int>(pic_b.rgba[src + 0u]));
        const int dg = std::abs(static_cast<int>(pic_a.rgba[src + 1u]) - static_cast<int>(pic_b.rgba[src + 1u]));
        const int db = std::abs(static_cast<int>(pic_a.rgba[src + 2u]) - static_cast<int>(pic_b.rgba[src + 2u]));
        const u32 local_max = static_cast<u32>(std::max({dr, dg, db}));
        if (local_max > 0u) {
            ++diff_pixels;
            if (local_max > max_channel_diff) {
                max_channel_diff = local_max;
            }
        }
        sum_abs += static_cast<double>(dr + dg + db);
        sum_sq += static_cast<double>(dr * dr + dg * dg + db * db);

        if (!out_diff_path.empty()) {
            const usize dst = i * 3u;
            if (local_max > 0u) {
                const u32 intensity = std::min<u32>(255u, 110u + local_max);
                diff_rgb[dst + 0u] = static_cast<u8>(intensity);
                diff_rgb[dst + 1u] = 24u;
                diff_rgb[dst + 2u] = 24u;
            } else {
                diff_rgb[dst + 0u] = static_cast<u8>(pic_a.rgba[src + 0u] / 4u);
                diff_rgb[dst + 1u] = static_cast<u8>(std::min<u32>(255u, static_cast<u32>(pic_a.rgba[src + 1u]) / 4u + 44u));
                diff_rgb[dst + 2u] = static_cast<u8>(pic_a.rgba[src + 2u] / 4u);
            }
        }
    }

    const double total_channels = static_cast<double>(pixel_count) * 3.0;
    const double mae = sum_abs / total_channels;
    const double mse = sum_sq / total_channels;
    const double psnr_db = (mse <= 0.0) ? 99.99 : (10.0 * std::log10((255.0 * 255.0) / mse));

    if (!out_diff_path.empty()) {
        if (!geai::observer::write_png(out_diff_path.c_str(), diff_rgb.data(), w, h)) {
            print_json_error("Failed to write diff PNG: " + out_diff_path);
            return 1;
        }
    }

    const bool ok = (mae <= threshold);
    char mae_buf[32];
    std::snprintf(mae_buf, sizeof(mae_buf), "%.4f", mae);

    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"width\":" << w
              << ",\"height\":" << h
              << ",\"diff_pixels\":" << diff_pixels
              << ",\"max_channel_diff\":" << max_channel_diff
              << ",\"mae\":" << mae_buf
              << ",\"psnr_db\":" << format_double(psnr_db)
              << ",\"threshold\":" << format_double(threshold);
    if (!out_diff_path.empty()) {
        std::cout << ",\"out\":\"" << json_escape(out_diff_path) << "\"";
    }
    std::cout << "}\n";
    return ok ? 0 : 1;
}


// Command 13: audit-visual (Deterministic Anti-Slop Visual QA Auditor)
// ============================================================================

int cmd_audit_visual(int argc, char** argv) {
    std::string image_path;
    std::string style_spec;
    u32 frames = 1u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], frames) || frames == 0u || frames > kMaxFrames) {
                print_json_error("Invalid --frames value (must be 1..256)");
                return 1;
            }
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg.size() >= 2u && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (image_path.empty()) {
            image_path = std::string(arg);
        } else {
            print_json_error("Unexpected positional argument: " + std::string(arg));
            return 1;
        }
    }

    if (image_path.empty()) {
        print_json_error("Missing required argument: <image.png>");
        return 1;
    }

    geai::style::StyleProfile profile{};
    std::string style_err;
    if (!load_style_arg(style_spec, profile, style_err)) {
        print_json_error(style_err);
        return 1;
    }

    geai::platform::Picture pic{};
    if (!geai::platform::load_picture(image_path, pic)) {
        print_json_error("Failed to load image: " + image_path);
        return 1;
    }

    const geai::qa::VisualAuditReport rep =
        geai::qa::audit_rgba8_strip(pic.rgba.data(), pic.width, pic.height, frames, profile.qa);

    std::cout << "{\"ok\":" << (rep.pass ? "true" : "false")
              << ",\"command\":\"audit-visual\""
              << ",\"image\":\"" << json_escape(normalize_slashes(image_path)) << "\""
              << ",\"preset\":\"" << json_escape(profile.preset) << "\""
              << ",\"width\":" << rep.width
              << ",\"height\":" << rep.height
              << ",\"frames\":" << rep.frames
              << ",\"unique_color_buckets\":" << rep.unique_color_buckets
              << ",\"dominant_color_ratio\":" << format_double(rep.dominant_color_ratio)
              << ",\"luminance_mean\":" << format_double(rep.luminance_mean)
              << ",\"luminance_stddev\":" << format_double(rep.luminance_stddev)
              << ",\"edge_density\":" << format_double(rep.edge_density)
              << ",\"inter_frame_motion_pct\":" << format_double(rep.inter_frame_motion_pct)
              << ",\"quality_score\":" << rep.quality_score
              << ",\"pass\":" << (rep.pass ? "true" : "false")
              << ",\"slop_flags\":[";
    for (usize i = 0u; i < rep.slop_flags.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.slop_flags[i]) << '"';
    }
    std::cout << "]}\n";
    return rep.pass ? 0 : 1;
}


// Command 22: qa-gate (Unified Anti-Slop Master Gatekeeper)
// ============================================================================

int cmd_qa_gate(int argc, char** argv) {
    std::string dll_path;
    std::string manifests_dir;
    std::string scenario_path;
    std::string style_spec = "tactical_clean";
    std::string out_path = "qa_gate_strip.png";
    std::string repo_root = ".";

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--manifests" && i + 1 < argc) {
            manifests_dir = argv[++i];
        } else if (arg == "--scenario" && i + 1 < argc) {
            scenario_path = argv[++i];
        } else if (arg == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else if (arg.starts_with("--")) {
            print_json_error("Unknown option: " + std::string(arg));
            return 1;
        } else if (dll_path.empty()) {
            dll_path = std::string(arg);
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    if (dll_path.empty() || manifests_dir.empty() || scenario_path.empty()) {
        print_json_error("Usage: geai_agent qa-gate <dll_path> --manifests <dir> --scenario <file.json> [--style <preset|file>] [--repo-root <dir>] [--out strip.png]");
        return 1;
    }

    std::vector<std::string> gate_failures;

    // Gate 1: Static multi-agent conflict check
    std::vector<geai::conflict::AgentSystemSpec> manifests;
    std::string merr;
    bool conflicts_ok = false;
    if (geai::conflict::load_manifest_directory(manifests_dir, manifests, merr)) {
        auto crep = geai::conflict::analyze_systems(manifests);
        geai::conflict::verify_owned_files_exist(manifests, repo_root, crep);
        conflicts_ok = crep.ok;
        if (!crep.ok) gate_failures.emplace_back("Conflict gate failed");
    } else {
        gate_failures.push_back("Manifest load failed: " + merr);
    }

    // Gate 2: Scenario + Determinism + Headless DX11 4-frame render
    geai::style::StyleProfile style_prof{};
    std::string serr;
    if (!load_style_arg(style_spec, style_prof, serr)) {
        print_json_error(serr);
        return 1;
    }
    std::string scen_text;
    if (!read_text_file(scenario_path, scen_text, serr)) {
        print_json_error(serr);
        return 1;
    }
    geai::sequencer::ScenarioSpec spec{};
    if (!geai::sequencer::parse_scenario_json(scen_text, spec, serr)) {
        print_json_error(serr);
        return 1;
    }

    geai::module::MultiModuleOrchestrator orch;
    if (!orch.load_module(dll_path, kModulePersistentBytes, serr) || !orch.finalize_schedule(serr)) {
        orch.unload_all(nullptr);
        print_json_error(serr);
        return 1;
    }

    FrameCaptureBuffer capture;
    capture.art_style = geai::style::to_c_art_style(style_prof);
    capture.has_art_style = true;
    capture.ambient_intensity = style_prof.ambient;
    capture.clear_r = style_prof.bg.r;
    capture.clear_g = style_prof.bg.g;
    capture.clear_b = style_prof.bg.b;
    capture.has_post_process_override = true;
    capture.post_process_override.enable_bloom = style_prof.enable_bloom;
    capture.post_process_override.bloom_threshold = style_prof.bloom_threshold;
    capture.post_process_override.bloom_intensity = style_prof.bloom_intensity;
    capture.post_process_override.exposure = style_prof.exposure;
    capture.post_process_override.vignette = style_prof.vignette;
    capture.has_fog_3d_override = style_prof.fog_enabled;
    capture.fog_3d_override.enabled = style_prof.fog_enabled;
    capture.fog_3d_override.start = style_prof.fog_start;
    capture.fog_3d_override.end = style_prof.fog_end;
    capture.fog_3d_override.r = style_prof.bg.r;
    capture.fog_3d_override.g = style_prof.bg.g;
    capture.fog_3d_override.b = style_prof.bg.b;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    if (orch.init_all(ctx) != 0) {
        orch.unload_all(&ctx);
        print_json_error("qa-gate init_all failed");
        return 1;
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 640u;
    gcfg.height = 360u;
    gcfg.headless = true;
    if (!renderer.init(gcfg, serr)) {
        orch.unload_all(&ctx);
        print_json_error(serr);
        return 1;
    }

    geai::gpu::KeyframeStrip strip;
    strip.init(640u, 360u, 4u);
    BuiltinMeshCache mesh_cache;
    std::vector<u8> rgb_tmp;

    std::vector<ScenarioExtendedInput> ext_inputs;
    parse_scenario_extended_inputs(scen_text, spec.ticks, ext_inputs);
    std::vector<GeaiInputRecord> inputs(spec.ticks);
    for (u32 t = 0u; t < spec.ticks; ++t) {
        inputs[t].tick = t;
        for (const auto& step : spec.steps) {
            if (t >= step.start_tick && t <= step.end_tick) {
                inputs[t].buttons |= step.buttons;
                inputs[t].mouse_buttons |= step.mouse_buttons;
                inputs[t].mouse_world_x = step.mouse_world_x;
                inputs[t].mouse_world_y = step.mouse_world_y;
            }
        }
        inputs[t].mouse_buttons |= ext_inputs[t].mouse_buttons;
    }

    const u64 init_hash = orch.combined_state_hash(ctx);
    u32 max_quads = 0u, max_meshes = 0u, max_lights = 0u;
    const u32 stride = std::max(1u, spec.ticks / 4u);
    u8 prev_keys[256]{};
    for (u32 t = 0u; t < spec.ticks; ++t) {
        capture.clear_frame();
        clear_host_error(&capture);
        apply_scenario_tick_inputs(ctx, capture, inputs[t], ext_inputs[t], prev_keys, 640u, 360u);
        capture.current_tick = t;
        if (orch.tick_all(ctx) != 0) {
            renderer.shutdown();
            orch.unload_all(&ctx);
            print_json_error("qa-gate tick_all failed");
            return 1;
        }
        max_quads = std::max<u32>(max_quads, static_cast<u32>(capture.quads.size() + capture.billboards_3d.size()));
        max_meshes = std::max<u32>(max_meshes, static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() + capture.meshes_3d_pbr_v3.size() + capture.skinned_meshes_3d.size()));
        max_lights = std::max<u32>(max_lights, static_cast<u32>(capture.lights.size() + capture.lights_3d.size()));
        if (strip.frame_count() < 4u && (t == 0u || ((t + 1u) % stride == 0u))) {
            render_captured_frame(renderer, capture, mesh_cache, false, static_cast<f32>(t) / 60.0f);
            if (renderer.readback_rgb24(rgb_tmp)) {
                strip.push_frame(rgb_tmp.data());
            }
        }
    }

    const u64 final_hash = orch.combined_state_hash(ctx);
    if (!strip.save_png(out_path)) {
        renderer.shutdown();
        orch.unload_all(&ctx);
        print_json_error("Failed to save qa-gate strip PNG to: " + out_path);
        return 1;
    }
    renderer.shutdown();
    orch.unload_all(&ctx);

    if (max_quads < spec.assertions.min_quads) gate_failures.emplace_back("min_quads failed");
    if (max_meshes < spec.assertions.min_meshes_3d) gate_failures.emplace_back("min_meshes_3d failed");
    if (max_lights < spec.assertions.min_lights) gate_failures.emplace_back("min_lights failed");
    if (capture.sfx_events < spec.assertions.min_sfx) gate_failures.emplace_back("min_sfx failed");
    if (capture.anomalies > spec.assertions.max_anomalies) gate_failures.emplace_back("anomalies exceeded");
    if (spec.assertions.require_state_change && final_hash == init_hash) gate_failures.emplace_back("state unchanged");

    std::string det_err;
    const bool deterministic = run_determinism_check({dll_path}, spec.ticks, inputs, &capture.art_style, final_hash, det_err, &spec.steps);
    if (!deterministic) gate_failures.push_back("determinism failed: " + det_err);

    // Gate 3: Anti-slop visual audit on captured 4-frame strip
    geai::platform::Picture strip_pic{};
    u32 visual_score = 0u;
    bool visual_pass = false;
    if (geai::platform::load_picture(out_path, strip_pic)) {
        const auto vrep = geai::qa::audit_rgba8_strip(strip_pic.rgba.data(), strip_pic.width, strip_pic.height, strip.frame_count(), style_prof.qa);
        visual_score = vrep.quality_score;
        visual_pass = vrep.pass;
        if (!vrep.pass) gate_failures.emplace_back("visual anti-slop audit failed");
    } else {
        gate_failures.emplace_back("failed to reload qa_gate strip PNG");
    }

    const bool pass = gate_failures.empty();
    std::cout << "{\"ok\":" << (pass ? "true" : "false")
              << ",\"command\":\"qa-gate\""
              << ",\"pass\":" << (pass ? "true" : "false")
              << ",\"conflicts_ok\":" << (conflicts_ok ? "true" : "false")
              << ",\"deterministic\":" << (deterministic ? "true" : "false")
              << ",\"visual_pass\":" << (visual_pass ? "true" : "false")
              << ",\"visual_score\":" << visual_score
              << ",\"state_hash\":\"" << format_hex_u64(final_hash) << "\""
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"";
    emit_anomaly_details_json(capture);
    std::cout << ",\"failures\":[";
    for (usize i = 0u; i < gate_failures.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(gate_failures[i]) << '"';
    }
    std::cout << "]}\n";
    return pass ? 0 : 1;
}

// ============================================================================
// Command 15: scene-validate / Command 16: scene-patch (Agent Scene Graph)
// ============================================================================

int cmd_scene_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent scene-validate <scene.json>");
        return 1;
    }
    std::string text;
    std::string io_err;
    if (!read_text_file(argv[2], text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::scene::SceneDoc doc{};
    geai::scene::SceneValidationReport rep{};
    const bool ok = geai::scene::parse_scene_json(text, doc, rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"scene-validate\""
              << ",\"name\":\"" << json_escape(doc.name) << "\""
              << ",\"entities\":" << rep.entity_count
              << ",\"prefabs\":" << rep.prefab_count
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}

int cmd_scene_patch(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent scene-patch <scene.json> <patch.json> [--out <out.json>]");
        return 1;
    }
    const std::string scene_path = argv[2];
    const std::string patch_path = argv[3];
    if (scene_path.rfind("--", 0u) == 0u || patch_path.rfind("--", 0u) == 0u) {
        print_json_error("Usage: geai_agent scene-patch <scene.json> <patch.json> [--out <out.json>]");
        return 1;
    }
    std::string out_path = scene_path;
    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    std::string scene_text, patch_text, io_err;
    if (!read_text_file(scene_path, scene_text, io_err) ||
        !read_text_file(patch_path, patch_text, io_err)) {
        print_json_error(io_err);
        return 1;
    }

    std::string patched_json;
    geai::scene::SceneValidationReport rep{};
    if (!geai::scene::apply_scene_patch_json(scene_text, patch_text, patched_json, rep)) {
        std::cout << "{\"ok\":false,\"command\":\"scene-patch\",\"errors\":[";
        for (usize i = 0u; i < rep.errors.size(); ++i) {
            if (i > 0u) std::cout << ',';
            std::cout << '"' << json_escape(rep.errors[i]) << '"';
        }
        std::cout << "]}\n";
        return 1;
    }

    const fs::path tmp_path = fs::path(out_path + ".tmp");
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f || !(f << patched_json) || !(f.flush(), f.good())) {
            std::error_code rm_ec;
            fs::remove(tmp_path, rm_ec);
            print_json_error("Failed to write patched scene: " + out_path);
            return 1;
        }
    }
    std::error_code ec;
    fs::rename(tmp_path, out_path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp_path, rm_ec);
        print_json_error("Failed to atomically replace patched scene: " + out_path + ": " + ec.message());
        return 1;
    }

    std::cout << "{\"ok\":true,\"command\":\"scene-patch\",\"out\":\""
              << json_escape(normalize_slashes(out_path))
              << "\",\"entities\":" << rep.entity_count
              << ",\"prefabs\":" << rep.prefab_count << "}\n";
    return 0;
}


// Command 18: input-validate (Declarative Input Action Map Gate)
// ============================================================================

int cmd_input_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent input-validate <input_map.json>");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(argv[2], text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::input::InputMap map{};
    std::string err;
    if (!geai::input::parse_input_map_json(text, map, err)) {
        print_json_error(err);
        return 1;
    }
    std::cout << "{\"ok\":true,\"command\":\"input-validate\",\"name\":\""
              << json_escape(map.name) << "\",\"actions\":" << map.bindings.size() << "}\n";
    return 0;
}

// ============================================================================
// Command 19: level-validate (Auto-Tiler & Shortest-Path Reachability Gate)
// ============================================================================

int cmd_level_validate(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Usage: geai_agent level-validate <level.json>");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(argv[2], text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::level::LevelMap lvl{};
    geai::level::LevelValidationReport rep{};
    const bool ok = geai::level::parse_and_validate_level_json(text, lvl, rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"level-validate\""
              << ",\"name\":\"" << json_escape(lvl.name) << "\""
              << ",\"width\":" << rep.width
              << ",\"height\":" << rep.height
              << ",\"spawns\":" << rep.spawn_count
              << ",\"goals\":" << rep.goal_count
              << ",\"goal_reachable\":" << (rep.goal_reachable ? "true" : "false")
              << ",\"shortest_path_steps\":" << rep.shortest_path_steps
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command 20: test-scenario (Declarative Scripted Playtest & Assertion Runner)
// ============================================================================

int cmd_test_scenario(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent test-scenario <dll_path> <scenario.json>");
        return 1;
    }
    const std::string dll_path = argv[2];
    const std::string scen_path = argv[3];

    std::string scen_text, io_err;
    if (!read_text_file(scen_path, scen_text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::sequencer::ScenarioSpec spec{};
    std::string serr;
    if (!geai::sequencer::parse_scenario_json(scen_text, spec, serr)) {
        print_json_error(serr);
        return 1;
    }

    geai::module::MultiModuleOrchestrator orch;
    std::string err;
    if (!orch.load_module(dll_path, kModulePersistentBytes, err) || !orch.finalize_schedule(err)) {
        orch.unload_all(nullptr);
        print_json_error(err);
        return 1;
    }

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    if (orch.init_all(ctx) != 0) {
        orch.unload_all(&ctx);
        print_json_error("Scenario init_all failed");
        return 1;
    }

    const u64 initial_hash = orch.combined_state_hash(ctx);
    std::vector<ScenarioExtendedInput> ext_inputs;
    parse_scenario_extended_inputs(scen_text, spec.ticks, ext_inputs);
    std::vector<GeaiInputRecord> inputs(spec.ticks);
    for (u32 t = 0u; t < spec.ticks; ++t) {
        inputs[t].tick = t;
        for (const auto& step : spec.steps) {
            if (t >= step.start_tick && t <= step.end_tick) {
                inputs[t].buttons |= step.buttons;
                inputs[t].mouse_buttons |= step.mouse_buttons;
                inputs[t].mouse_world_x = step.mouse_world_x;
                inputs[t].mouse_world_y = step.mouse_world_y;
            }
        }
        inputs[t].mouse_buttons |= ext_inputs[t].mouse_buttons;
    }

    u32 max_quads = 0u, max_meshes = 0u, max_lights = 0u;
    u8 prev_keys[256]{};
    for (u32 t = 0u; t < spec.ticks; ++t) {
        capture.clear_frame();
        clear_host_error(&capture);
        apply_scenario_tick_inputs(ctx, capture, inputs[t], ext_inputs[t], prev_keys, 640u, 360u);
        capture.current_tick = t;
        if (orch.tick_all(ctx) != 0) {
            orch.unload_all(&ctx);
            print_json_error("Scenario tick_all failed at tick " + std::to_string(t));
            return 1;
        }
        max_quads = std::max<u32>(max_quads, static_cast<u32>(capture.quads.size() + capture.billboards_3d.size()));
        max_meshes = std::max<u32>(max_meshes, static_cast<u32>(capture.meshes_3d.size() + capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() + capture.meshes_3d_pbr_v3.size() + capture.skinned_meshes_3d.size()));
        max_lights = std::max<u32>(max_lights, static_cast<u32>(capture.lights.size() + capture.lights_3d.size()));
    }

    const u64 final_hash = orch.combined_state_hash(ctx);
    orch.unload_all(&ctx);

    std::vector<std::string> failures;
    if (max_quads < spec.assertions.min_quads)
        failures.push_back("max_quads (" + std::to_string(max_quads) + ") < min_quads (" + std::to_string(spec.assertions.min_quads) + ")");
    if (max_meshes < spec.assertions.min_meshes_3d)
        failures.push_back("max_meshes_3d (" + std::to_string(max_meshes) + ") < min_meshes_3d (" + std::to_string(spec.assertions.min_meshes_3d) + ")");
    if (max_lights < spec.assertions.min_lights)
        failures.push_back("max_lights (" + std::to_string(max_lights) + ") < min_lights (" + std::to_string(spec.assertions.min_lights) + ")");
    if (capture.sfx_events < spec.assertions.min_sfx)
        failures.push_back("sfx_events (" + std::to_string(capture.sfx_events) + ") < min_sfx (" + std::to_string(spec.assertions.min_sfx) + ")");
    if (capture.anomalies > spec.assertions.max_anomalies)
        failures.push_back("anomalies (" + std::to_string(capture.anomalies) + ") > max_anomalies (" + std::to_string(spec.assertions.max_anomalies) + ")");
    if (spec.assertions.require_state_change && final_hash == initial_hash)
        failures.emplace_back("Simulation state did not change from initial_hash");
    if (spec.assertions.require_deterministic) {
        std::string det_err;
        if (!run_determinism_check({dll_path}, spec.ticks, inputs, nullptr, final_hash, det_err, &spec.steps)) {
            failures.push_back("Determinism check failed: " + det_err);
        }
    }

    const bool pass = failures.empty();
    std::cout << "{\"ok\":" << (pass ? "true" : "false")
              << ",\"command\":\"test-scenario\""
              << ",\"scenario\":\"" << json_escape(spec.name) << "\""
              << ",\"ticks\":" << spec.ticks
              << ",\"max_quads\":" << max_quads
              << ",\"max_meshes_3d\":" << max_meshes
              << ",\"max_lights\":" << max_lights
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"anomalies\":" << capture.anomalies;
    emit_anomaly_details_json(capture);
    std::cout << ",\"state_hash\":\"" << format_hex_u64(final_hash) << "\""
              << ",\"failures\":[";
    for (usize i = 0u; i < failures.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(failures[i]) << '"';
    }
    std::cout << "]}\n";
    return pass ? 0 : 1;
}

// ============================================================================
// Command: playtest-bot (Autonomous Persona-Driven Gameplay QA Bot)
// ============================================================================

int cmd_playtest_bot(int argc, char** argv) {
    std::string dll_path;
    std::string persona = "explorer";
    std::string style_spec;
    std::string out_heatmap_path;
    bool visual_audit = false;
    u32 ticks = 600u;
    u64 seed = 0xB07C0DEULL;

    for (int i = 2; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--persona" && i + 1 < argc) {
            persona = argv[++i];
        } else if (a == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --ticks for playtest-bot");
                return 1;
            }
        } else if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64_arg(argv[++i], seed)) {
                print_json_error("Invalid --seed for playtest-bot");
                return 1;
            }
        } else if (a == "--visual-audit") {
            visual_audit = true;
        } else if (a == "--style" && i + 1 < argc) {
            style_spec = argv[++i];
        } else if (a == "--out" && i + 1 < argc) {
            out_heatmap_path = argv[++i];
        } else if (a.size() >= 2u && a[0] == '-' && a[1] == '-') {
            print_json_error("Unknown or incomplete flag for playtest-bot: " + std::string(a));
            return 1;
        } else if (dll_path.empty()) {
            dll_path = std::string(a);
        } else {
            print_json_error("Unexpected positional argument for playtest-bot: " + std::string(a));
            return 1;
        }
    }

    if (dll_path.empty()) {
        print_json_error("Usage: geai_agent playtest-bot <dll_path> [--persona explorer|combat|speedrunner] [--ticks N] [--seed S] [--visual-audit] [--style <preset|file>] [--out heatmap.json]");
        return 1;
    }
    if (persona != "explorer" && persona != "combat" && persona != "speedrunner") {
        print_json_error("Invalid --persona for playtest-bot: " + persona + " (valid: explorer, combat, speedrunner)");
        return 1;
    }

    geai::style::StyleProfile style_prof{};
    if (visual_audit || !style_spec.empty()) {
        std::string serr;
        if (!load_style_arg(style_spec.empty() ? std::string_view("tactical_clean") : std::string_view(style_spec),
                            style_prof,
                            serr)) {
            print_json_error(serr);
            return 1;
        }
    }

    geai::module::MultiModuleOrchestrator orch;
    std::string err;
    if (!orch.load_module(dll_path, kModulePersistentBytes, err) || !orch.finalize_schedule(err)) {
        orch.unload_all(nullptr);
        print_json_error("playtest-bot load failed: " + err);
        return 1;
    }

    FrameCaptureBuffer capture;
    if (visual_audit || !style_spec.empty()) {
        capture.art_style = geai::style::to_c_art_style(style_prof);
        capture.has_art_style = true;
        capture.ambient_intensity = style_prof.ambient;
        capture.clear_r = style_prof.bg.r;
        capture.clear_g = style_prof.bg.g;
        capture.clear_b = style_prof.bg.b;
        capture.has_post_process_override = true;
        capture.post_process_override.enable_bloom = style_prof.enable_bloom;
        capture.post_process_override.bloom_threshold = style_prof.bloom_threshold;
        capture.post_process_override.bloom_intensity = style_prof.bloom_intensity;
        capture.post_process_override.exposure = style_prof.exposure;
        capture.post_process_override.vignette = style_prof.vignette;
        capture.has_fog_3d_override = style_prof.fog_enabled;
        capture.fog_3d_override.enabled = style_prof.fog_enabled;
        capture.fog_3d_override.start = style_prof.fog_start;
        capture.fog_3d_override.end = style_prof.fog_end;
        capture.fog_3d_override.r = style_prof.bg.r;
        capture.fog_3d_override.g = style_prof.bg.g;
        capture.fog_3d_override.b = style_prof.bg.b;
    }

    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    if (orch.init_all(ctx) != 0) {
        orch.unload_all(&ctx);
        print_json_error("playtest-bot init_all failed");
        return 1;
    }

    auto ieq = [](std::string_view a, std::string_view b) noexcept -> bool {
        if (a.size() != b.size()) return false;
        for (usize i = 0u; i < a.size(); ++i) {
            unsigned char ca = static_cast<unsigned char>(a[i]);
            unsigned char cb = static_cast<unsigned char>(b[i]);
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca - 'A' + 'a');
            if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb - 'A' + 'a');
            if (ca != cb) return false;
        }
        return true;
    };

    auto is_player_tag = [&](const CapturedEntityMeta& m) noexcept -> bool {
        return ieq(m.tag, "player") || ieq(m.tag, "hero") || ieq(m.tag, "rover");
    };

    auto find_nearest = [&](const CapturedEntityMeta& player,
                            std::initializer_list<std::string_view> tags) noexcept -> const CapturedEntityMeta* {
        const CapturedEntityMeta* best = nullptr;
        f32 best_d2 = 1e30f;
        for (const auto& m : capture.entities_meta) {
            if (&m == &player) continue;
            bool match = false;
            for (const std::string_view t : tags) {
                if (ieq(m.tag, t)) {
                    match = true;
                    break;
                }
            }
            if (!match) continue;
            const bool use_xz = capture.has_camera_3d;
            const f32 dx = m.x - player.x;
            const f32 dy = use_xz ? (m.z - player.z) : (m.y - player.y);
            const f32 d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best = &m;
            }
        }
        return best;
    };

    auto steer_toward = [&](const CapturedEntityMeta& player,
                            const CapturedEntityMeta& target) noexcept -> u32 {
        const bool use_xz = capture.has_camera_3d;
        const f32 dx = target.x - player.x;
        const f32 dy = use_xz ? (target.z - player.z) : (target.y - player.y);
        constexpr f32 kDeadzone = 0.15f;
        u32 btns = 0u;
        if (dx > kDeadzone) btns |= GEAI_BTN_RIGHT;
        else if (dx < -kDeadzone) btns |= GEAI_BTN_LEFT;
        if (dy > kDeadzone) btns |= GEAI_BTN_UP;
        else if (dy < -kDeadzone) btns |= GEAI_BTN_DOWN;
        return btns;
    };

    geai::PCG32 rng(seed);
    u64 prev_hash = orch.combined_state_hash(ctx);
    u32 unique_transitions = 0u;
    u32 max_static_streak = 0u;
    u32 cur_static_streak = 0u;
    u32 max_draws = 0u;
    u32 entities_seen = 0u;
    u32 closed_loop_ticks = 0u;
    f64 total_us = 0.0;

    struct PosSample {
        f32 x = 0.0f;
        f32 y = 0.0f;
        f32 z = 0.0f;
    };
    struct MilestoneSample {
        u32 tick = 0u;
        u32 draws = 0u;
        u64 sfx_events = 0u;
        u32 static_streak = 0u;
    };
    constexpr usize kMaxPosSamples = 4096u;
    constexpr u32 kHeatmapGridSize = 16u;
    const u32 pos_sample_stride = std::max<u32>(1u, ticks / static_cast<u32>(kMaxPosSamples));
    const u32 milestone_stride = std::max<u32>(1u, ticks / 16u);
    std::vector<PosSample> pos_samples;
    std::vector<MilestoneSample> milestones;
    bool any_3d_sample = false;
    if (!out_heatmap_path.empty()) {
        pos_samples.reserve(std::min<usize>(ticks, kMaxPosSamples));
        milestones.reserve(16u);
    }

    geai::gpu::Dx11Renderer audit_renderer;
    BuiltinMeshCache audit_mesh_cache;
    bool audit_renderer_ready = false;
    constexpr u32 kAuditFrameW = 640u;
    constexpr u32 kAuditFrameH = 360u;
    const u32 audit_target_frames = std::min<u32>(ticks, 4u);
    std::vector<u32> audit_capture_ticks;
    if (visual_audit) {
        geai::gpu::GpuConfig gcfg{};
        gcfg.width = kAuditFrameW;
        gcfg.height = kAuditFrameH;
        gcfg.headless = true;
        std::string rerr;
        if (!audit_renderer.init(gcfg, rerr)) {
            orch.unload_all(&ctx);
            print_json_error("playtest-bot visual audit DX11 init failed: " + rerr);
            return 1;
        }
        audit_renderer_ready = true;
        audit_capture_ticks.reserve(audit_target_frames);
        if (audit_target_frames <= 1u) {
            audit_capture_ticks.push_back(ticks - 1u);
        } else {
            for (u32 fi = 0u; fi < audit_target_frames; ++fi) {
                audit_capture_ticks.push_back(static_cast<u32>(
                    (static_cast<u64>(fi) * static_cast<u64>(ticks - 1u)) /
                    static_cast<u64>(audit_target_frames - 1u)));
            }
        }
    }
    std::vector<std::vector<u8>> audit_frames_rgb;
    usize next_audit_idx = 0u;

    for (u32 t = 0u; t < ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        u32 btns = 0u;
        u32 mouse_btns = 0u;
        bool guided = false;

        const CapturedEntityMeta* player = nullptr;
        for (const auto& m : capture.entities_meta) {
            if (is_player_tag(m)) {
                player = &m;
                break;
            }
        }

        if (persona == "speedrunner") {
            const CapturedEntityMeta* goal = player
                ? find_nearest(*player, {"goal", "checkpoint"})
                : nullptr;
            if (player && goal) {
                btns = steer_toward(*player, *goal) | GEAI_BTN_DASH;
                if ((t % 30u) == 0u) btns |= GEAI_BTN_JUMP;
                guided = true;
            } else {
                btns |= GEAI_BTN_UP | GEAI_BTN_RIGHT;
                if ((t % 18u) < 4u) btns |= GEAI_BTN_DASH;
                if ((t % 30u) == 0u) btns |= GEAI_BTN_JUMP;
            }
        } else if (persona == "combat") {
            const CapturedEntityMeta* enemy = player
                ? find_nearest(*player, {"enemy", "boss", "target"})
                : nullptr;
            if (player && enemy) {
                const bool use_xz = capture.has_camera_3d;
                btns = steer_toward(*player, *enemy) | GEAI_BTN_ACTION;
                if ((t % 12u) < 3u) btns |= GEAI_BTN_DASH;
                mouse_btns = GEAI_MOUSE_LMB;
                ctx.mouse_world_x = enemy->x;
                ctx.mouse_world_y = use_xz ? enemy->z : enemy->y;
                guided = true;
            } else {
                const u32 dir = (t / 25u) % 4u;
                btns |= (1u << dir) | GEAI_BTN_ACTION;
                if ((t % 12u) < 3u) btns |= GEAI_BTN_DASH;
                mouse_btns = GEAI_MOUSE_LMB;
                ctx.mouse_world_x = static_cast<f32>(rng.next_f32() * 16.0f - 8.0f);
                ctx.mouse_world_y = static_cast<f32>(rng.next_f32() * 10.0f - 5.0f);
            }
        } else {
            // explorer: steer toward nearest pickup/item/goal/npc if present; otherwise sweep directions
            const CapturedEntityMeta* poi = player
                ? find_nearest(*player, {"pickup", "item", "goal", "npc"})
                : nullptr;
            if (player && poi) {
                btns = steer_toward(*player, *poi);
                if ((t % 20u) == 0u) btns |= GEAI_BTN_INTERACT;
                guided = true;
            } else {
                const u32 phase = (t / 40u) % 6u;
                if (phase == 0u) btns = GEAI_BTN_RIGHT;
                else if (phase == 1u) btns = GEAI_BTN_UP;
                else if (phase == 2u) btns = GEAI_BTN_LEFT;
                else if (phase == 3u) btns = GEAI_BTN_DOWN;
                else if (phase == 4u) btns = GEAI_BTN_RIGHT | GEAI_BTN_UP | GEAI_BTN_DASH;
                else btns = GEAI_BTN_LEFT | GEAI_BTN_ACTION;
                if ((t % 20u) == 0u) btns |= GEAI_BTN_INTERACT;
            }
        }

        if (guided) {
            ++closed_loop_ticks;
        }

        ctx.buttons = btns;
        ctx.mouse_buttons = mouse_btns;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;

        // Sync ABI v4.5/v4.6 input_state keyboard + edge flags with ctx.buttons
        auto sync_key = [&](u8 vk, bool down) noexcept {
            const bool was_down = (capture.input_state.keys[vk] != 0u);
            capture.input_state.keys[vk] = down ? 1u : 0u;
            capture.input_state.keys_pressed[vk] = (down && !was_down) ? 1u : 0u;
        };
        sync_key('W', (btns & GEAI_BTN_UP) != 0u);
        sync_key('S', (btns & GEAI_BTN_DOWN) != 0u);
        sync_key('A', (btns & GEAI_BTN_LEFT) != 0u);
        sync_key('D', (btns & GEAI_BTN_RIGHT) != 0u);
        sync_key('E', (btns & GEAI_BTN_INTERACT) != 0u);
        sync_key(0x20u, (btns & (GEAI_BTN_JUMP | GEAI_BTN_ACTION)) != 0u);  // VK_SPACE
        sync_key(0x10u, (btns & GEAI_BTN_DASH) != 0u);                      // VK_SHIFT

        capture.current_tick = t;
        capture.clear_frame();
        clear_host_error(&capture);
        capture.ui_prev_mouse_buttons = capture.ui_mouse_buttons;
        capture.ui_mouse_buttons = ctx.mouse_buttons;
        capture.ui_buttons_mask = ctx.buttons;
        if ((capture.ui_mouse_buttons & GEAI_MOUSE_LMB) == 0u) {
            capture.ui_active_slider_id = 0u;
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (orch.tick_all(ctx) != 0) {
            if (audit_renderer_ready) {
                audit_renderer.shutdown();
            }
            orch.unload_all(&ctx);
            print_json_error("playtest-bot tick_all crashed at tick " + std::to_string(t));
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        total_us += std::chrono::duration<f64, std::micro>(t1 - t0).count();

        if (audit_renderer_ready && next_audit_idx < audit_capture_ticks.size() &&
            t == audit_capture_ticks[next_audit_idx]) {
            render_captured_frame(audit_renderer, capture, audit_mesh_cache, false, static_cast<f32>(t) / 60.0f);
            std::vector<u8> rgb24;
            if (!audit_renderer.readback_rgb24(rgb24) ||
                rgb24.size() < static_cast<usize>(kAuditFrameW) * static_cast<usize>(kAuditFrameH) * 3u) {
                audit_renderer.shutdown();
                orch.unload_all(&ctx);
                print_json_error("playtest-bot visual audit readback failed");
                return 1;
            }
            audit_frames_rgb.push_back(std::move(rgb24));
            ++next_audit_idx;
        }

        entities_seen = std::max<u32>(entities_seen, static_cast<u32>(capture.entities_meta.size()));

        const u32 draws = static_cast<u32>(capture.quads.size() + capture.meshes_3d.size() +
                                           capture.meshes_3d_pbr.size() + capture.meshes_3d_pbr_v2.size() +
                                           capture.skinned_meshes_3d.size() +
                                           capture.billboards_3d.size() + capture.decals_3d.size() +
                                           capture.waters_3d.size());
        max_draws = std::max(max_draws, draws);

        const u64 cur_hash = orch.combined_state_hash(ctx);
        if (cur_hash != prev_hash) {
            ++unique_transitions;
            cur_static_streak = 0u;
            prev_hash = cur_hash;
        } else {
            ++cur_static_streak;
            max_static_streak = std::max(max_static_streak, cur_static_streak);
        }

        if (!out_heatmap_path.empty()) {
            const CapturedEntityMeta* post_player = nullptr;
            for (const auto& m : capture.entities_meta) {
                if (is_player_tag(m)) {
                    post_player = &m;
                    break;
                }
            }
            if (post_player) {
                if (std::isfinite(post_player->x) && std::isfinite(post_player->y) && std::isfinite(post_player->z)) {
                    if (capture.has_camera_3d || std::fabs(post_player->z) > 1e-4f) {
                        any_3d_sample = true;
                    }
                    if ((t % pos_sample_stride) == 0u && pos_samples.size() < kMaxPosSamples) {
                        pos_samples.push_back(PosSample{post_player->x, post_player->y, post_player->z});
                    }
                }
            }
            if (((t + 1u) % milestone_stride) == 0u || (t + 1u) == ticks) {
                if (milestones.size() < 16u) {
                    milestones.push_back(MilestoneSample{t + 1u, draws, capture.sfx_events, cur_static_streak});
                }
            }
        }
    }

    geai::qa::VisualAuditReport vrep{};
    bool has_visual_audit = false;
    if (visual_audit) {
        if (audit_renderer_ready) {
            audit_renderer.shutdown();
            audit_renderer_ready = false;
        }
        const u32 fcount = static_cast<u32>(audit_frames_rgb.size());
        if (fcount == 0u) {
            orch.unload_all(&ctx);
            print_json_error("playtest-bot visual audit captured no frames");
            return 1;
        }
        const u32 strip_w = kAuditFrameW * fcount;
        std::vector<u8> rgba(static_cast<usize>(strip_w) * static_cast<usize>(kAuditFrameH) * 4u, 255u);
        for (u32 f = 0u; f < fcount; ++f) {
            const auto& rgb = audit_frames_rgb[f];
            for (u32 y = 0u; y < kAuditFrameH; ++y) {
                for (u32 x = 0u; x < kAuditFrameW; ++x) {
                    const usize src = (static_cast<usize>(y) * kAuditFrameW + x) * 3u;
                    const usize dst = (static_cast<usize>(y) * strip_w + (f * kAuditFrameW + x)) * 4u;
                    rgba[dst + 0u] = rgb[src + 0u];
                    rgba[dst + 1u] = rgb[src + 1u];
                    rgba[dst + 2u] = rgb[src + 2u];
                    rgba[dst + 3u] = 255u;
                }
            }
        }
        vrep = geai::qa::audit_rgba8_strip(rgba.data(), strip_w, kAuditFrameH, fcount, style_prof.qa);
        has_visual_audit = true;
    }

    const bool soft_lock = (ticks >= 120u && (unique_transitions < 4u || max_static_streak > ticks / 2u));
    const bool pass = !soft_lock && capture.anomalies == 0u && max_draws > 0u && (!has_visual_audit || vrep.pass);
    const f64 avg_us = total_us / static_cast<f64>(ticks);
    orch.unload_all(&ctx);

    if (!out_heatmap_path.empty()) {
        const bool use_xz = any_3d_sample;
        bool has_bounds = false;
        f32 min_x = 0.0f, max_x = 0.0f, min_y = 0.0f, max_y = 0.0f;
        for (const auto& s : pos_samples) {
            const f32 px = s.x;
            const f32 py = use_xz ? s.z : s.y;
            if (!has_bounds) {
                min_x = max_x = px;
                min_y = max_y = py;
                has_bounds = true;
            } else {
                min_x = std::min(min_x, px);
                max_x = std::max(max_x, px);
                min_y = std::min(min_y, py);
                max_y = std::max(max_y, py);
            }
        }
        u32 grid[kHeatmapGridSize][kHeatmapGridSize]{};
        const f32 span_x = (has_bounds && (max_x - min_x) > 1e-4f) ? (max_x - min_x) : 1.0f;
        const f32 span_y = (has_bounds && (max_y - min_y) > 1e-4f) ? (max_y - min_y) : 1.0f;
        if (has_bounds) {
            for (const auto& s : pos_samples) {
                const f32 px = s.x;
                const f32 py = use_xz ? s.z : s.y;
                const f32 nx = (px - min_x) / span_x;
                const f32 ny = (py - min_y) / span_y;
                const int gx = std::clamp(
                    static_cast<int>(nx * static_cast<f32>(kHeatmapGridSize)),
                    0,
                    static_cast<int>(kHeatmapGridSize - 1u));
                const int gy = std::clamp(
                    static_cast<int>(ny * static_cast<f32>(kHeatmapGridSize)),
                    0,
                    static_cast<int>(kHeatmapGridSize - 1u));
                grid[gy][gx] += 1u;
            }
        }
        u32 visited_cells = 0u;
        for (u32 gy = 0u; gy < kHeatmapGridSize; ++gy) {
            for (u32 gx = 0u; gx < kHeatmapGridSize; ++gx) {
                if (grid[gy][gx] > 0u) {
                    ++visited_cells;
                }
            }
        }
        const double coverage_pct = (static_cast<double>(visited_cells) * 100.0) /
                                    static_cast<double>(kHeatmapGridSize * kHeatmapGridSize);

        std::ofstream hf(out_heatmap_path, std::ios::binary | std::ios::trunc);
        if (!hf) {
            print_json_error("Failed to write playtest-bot heatmap JSON: " + out_heatmap_path);
            return 1;
        }
        hf << "{\"persona\":\"" << json_escape(persona) << "\""
           << ",\"ticks\":" << ticks
           << ",\"bounds\":{\"min_x\":" << format_double(static_cast<double>(min_x))
           << ",\"max_x\":" << format_double(static_cast<double>(max_x))
           << ",\"min_y\":" << format_double(static_cast<double>(min_y))
           << ",\"max_y\":" << format_double(static_cast<double>(max_y)) << "}"
           << ",\"grid_size\":" << kHeatmapGridSize
           << ",\"heatmap\":[";
        for (u32 gy = 0u; gy < kHeatmapGridSize; ++gy) {
            if (gy > 0u) hf << ',';
            hf << '[';
            for (u32 gx = 0u; gx < kHeatmapGridSize; ++gx) {
                if (gx > 0u) hf << ',';
                hf << grid[gy][gx];
            }
            hf << ']';
        }
        hf << "]"
           << ",\"coverage_pct\":" << format_double(coverage_pct)
           << ",\"entities_seen\":" << entities_seen
           << ",\"soft_lock_detected\":" << (soft_lock ? "true" : "false")
           << ",\"samples\":" << pos_samples.size()
           << ",\"milestones\":[";
        for (usize i = 0u; i < milestones.size(); ++i) {
            if (i > 0u) hf << ',';
            hf << "{\"tick\":" << milestones[i].tick
               << ",\"draws\":" << milestones[i].draws
               << ",\"sfx_events\":" << milestones[i].sfx_events
               << ",\"static_streak\":" << milestones[i].static_streak << "}";
        }
        hf << "]}\n";
        hf.flush();
        if (!hf.good()) {
            print_json_error("Failed to flush playtest-bot heatmap JSON: " + out_heatmap_path);
            return 1;
        }
    }

    std::cout << "{\"ok\":" << (pass ? "true" : "false")
              << ",\"command\":\"playtest-bot\""
              << ",\"persona\":\"" << json_escape(persona) << "\""
              << ",\"ticks\":" << ticks
              << ",\"closed_loop\":true"
              << ",\"entities_seen\":" << entities_seen
              << ",\"closed_loop_ticks\":" << closed_loop_ticks
              << ",\"unique_state_transitions\":" << unique_transitions
              << ",\"max_static_streak\":" << max_static_streak
              << ",\"soft_lock_detected\":" << (soft_lock ? "true" : "false")
              << ",\"max_draws\":" << max_draws
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"anomalies\":" << capture.anomalies
              << ",\"avg_tick_us\":" << avg_us
              << ",\"final_hash\":\"" << format_hex_u64(prev_hash) << "\"";
    if (!out_heatmap_path.empty()) {
        std::cout << ",\"heatmap_out\":\"" << json_escape(normalize_slashes(out_heatmap_path)) << "\"";
    }
    if (has_visual_audit) {
        std::cout << ",\"visual_audit\":{\"passed\":" << (vrep.pass ? "true" : "false")
                  << ",\"score\":" << vrep.quality_score
                  << ",\"flags\":[";
        for (usize i = 0u; i < vrep.slop_flags.size(); ++i) {
            if (i > 0u) std::cout << ',';
            std::cout << '"' << json_escape(vrep.slop_flags[i]) << '"';
        }
        std::cout << "]}";
    }
    std::cout << "}\n";
    return pass ? 0 : 1;
}

}  // namespace geai::agent
