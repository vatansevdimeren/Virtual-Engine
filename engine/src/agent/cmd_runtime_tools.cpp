#include "agent/cmd_runtime_internal.hpp"

#include "geai/memory.hpp"
#include "geai/trace_export.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::agent {

namespace {

// ============================================================================
// Tool-Specific Helpers
// ============================================================================

void append_transformed_mesh(std::vector<geai::gpu::MeshVertex3D>& dst_v,
                             std::vector<u32>& dst_i,
                             const std::vector<geai::gpu::MeshVertex3D>& src_v,
                             const std::vector<u32>& src_i,
                             f32 sx,
                             f32 sy,
                             f32 sz,
                             f32 yaw_rad,
                             f32 tx,
                             f32 ty,
                             f32 tz) {
    const u32 base_index = static_cast<u32>(dst_v.size());
    const f32 c = std::cos(yaw_rad);
    const f32 s = std::sin(yaw_rad);

    for (const auto& v : src_v) {
        geai::gpu::MeshVertex3D out = v;
        const f32 lx = v.px * sx;
        const f32 ly = v.py * sy;
        const f32 lz = v.pz * sz;

        out.px = lx * c + lz * s + tx;
        out.py = ly + ty;
        out.pz = -lx * s + lz * c + tz;

        const f32 inx = (std::fabs(sx) > 1e-6f) ? (v.nx / sx) : v.nx;
        const f32 iny = (std::fabs(sy) > 1e-6f) ? (v.ny / sy) : v.ny;
        const f32 inz = (std::fabs(sz) > 1e-6f) ? (v.nz / sz) : v.nz;
        const f32 rnx = inx * c + inz * s;
        const f32 rnz = -inx * s + inz * c;
        const f32 nlen = std::sqrt(rnx * rnx + iny * iny + rnz * rnz);
        if (nlen > 1e-6f) {
            out.nx = rnx / nlen;
            out.ny = iny / nlen;
            out.nz = rnz / nlen;
        } else {
            out.nx = 0.0f;
            out.ny = 1.0f;
            out.nz = 0.0f;
        }
        dst_v.push_back(out);
    }

    for (u32 idx : src_i) {
        dst_i.push_back(base_index + idx);
    }
}

void write_csv_json_array(std::ostream& os, const char* csv) {
    os << '[';
    if (csv && csv[0] != '\0') {
        std::string_view view(csv);
        bool first = true;
        usize pos = 0u;
        while (pos < view.size()) {
            const usize comma = view.find(',', pos);
            const usize end = (comma == std::string_view::npos) ? view.size() : comma;
            std::string_view token = view.substr(pos, end - pos);
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) {
                token.remove_prefix(1u);
            }
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) {
                token.remove_suffix(1u);
            }
            if (!token.empty()) {
                if (!first) os << ',';
                os << '"' << json_escape(token) << '"';
                first = false;
            }
            if (comma == std::string_view::npos) {
                break;
            }
            pos = comma + 1u;
        }
    }
    os << ']';
}

}  // namespace

// ============================================================================
// Command: render-3d-demo (Headless DX11 3D + HDR Bloom Verification Scene)
// ============================================================================

int cmd_render_3d_demo(int argc, char** argv) {
    std::string out_path = "demo3d.png";
    std::string obj_path;
    u32 width = 640u;
    u32 height = 360u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--obj" && i + 1 < argc) {
            obj_path = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u || width > kMaxDimension) {
                print_json_error("Invalid --width value (must be 1..8192)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u || height > kMaxDimension) {
                print_json_error("Invalid --height value (must be 1..8192)");
                return 1;
            }
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;
    std::vector<geai::gpu::MeshVertex3D> tmp_v;
    std::vector<u32> tmp_i;
    std::string err;

    // Ground plane
    geai::gpu::build_plane_mesh(16.0f, 16.0f, 0.14f, 0.17f, 0.24f, tmp_v, tmp_i);
    append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    // Pedestal base
    tmp_v.clear();
    tmp_i.clear();
    geai::gpu::build_cube_mesh(1.0f, 0.28f, 0.33f, 0.44f, tmp_v, tmp_i);
    append_transformed_mesh(verts, indices, tmp_v, tmp_i, 3.6f, 0.5f, 3.6f, 0.0f, 0.0f, 0.25f, 0.0f);

    if (!obj_path.empty()) {
        std::string obj_text;
        if (!read_text_file(obj_path, obj_text, err)) {
            print_json_error(err);
            return 1;
        }
        tmp_v.clear();
        tmp_i.clear();
        if (!geai::gpu::load_obj_mesh(obj_text, 0.85f, 0.88f, 0.94f, tmp_v, tmp_i, err)) {
            print_json_error("Failed to load OBJ mesh: " + err);
            return 1;
        }
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 1.0f, 1.0f, 0.35f, 0.0f, 0.5f, 0.0f);
    } else {
        // Pedestal mid tier
        tmp_v.clear();
        tmp_i.clear();
        geai::gpu::build_cube_mesh(1.0f, 0.20f, 0.58f, 0.78f, tmp_v, tmp_i);
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 2.2f, 0.45f, 2.2f, 0.35f, 0.0f, 0.725f, 0.0f);

        // Central tower core
        tmp_v.clear();
        tmp_i.clear();
        geai::gpu::build_cube_mesh(1.0f, 0.92f, 0.42f, 0.22f, tmp_v, tmp_i);
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 2.4f, 1.0f, 0.0f, 0.0f, 2.15f, 0.0f);

        // Crown diamond cube
        tmp_v.clear();
        tmp_i.clear();
        geai::gpu::build_cube_mesh(1.0f, 0.30f, 0.94f, 0.86f, tmp_v, tmp_i);
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 0.75f, 0.75f, 0.75f, 0.785398f, 0.0f, 3.85f, 0.0f);
    }

    // Four flanking pillars
    tmp_v.clear();
    tmp_i.clear();
    geai::gpu::build_cube_mesh(1.0f, 0.46f, 0.48f, 0.60f, tmp_v, tmp_i);
    const f32 pillar_offset = 3.2f;
    const f32 coords[4][2] = {
        {-pillar_offset, -pillar_offset},
        { pillar_offset, -pillar_offset},
        {-pillar_offset,  pillar_offset},
        { pillar_offset,  pillar_offset},
    };
    for (const auto& p : coords) {
        append_transformed_mesh(verts, indices, tmp_v, tmp_i, 0.65f, 1.8f, 0.65f, 0.0f, p[0], 0.9f, p[1]);
    }

    // 3 colored dynamic 3D point lights
    const geai::gpu::PointLight3D lights[3] = {
        {{-2.8f, 2.8f, -2.6f}, 11.0f, 0.15f, 0.95f, 1.0f, 3.2f},   // Cyan key
        {{ 3.0f, 2.4f, -1.8f}, 10.5f, 1.0f,  0.30f, 0.72f, 3.0f},  // Magenta fill
        {{ 0.0f, 4.6f,  2.8f}, 12.0f, 1.0f,  0.72f, 0.20f, 3.4f},  // Amber rim
    };

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = width;
    cfg.height = height;
    cfg.headless = true;
    if (!renderer.init(cfg, err)) {
        print_json_error(err);
        return 1;
    }

    geai::gpu::PostProcessConfig pp{};
    pp.enable_bloom = true;
    pp.bloom_threshold = 0.75f;
    pp.bloom_intensity = 0.70f;
    pp.exposure = 1.20f;
    pp.vignette = 0.22f;
    renderer.set_post_process(pp);

    geai::gpu::Camera3D cam{};
    cam.pos = {5.8f, 4.4f, -6.2f};
    cam.target = {0.0f, 1.6f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = 52.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;

    renderer.begin_frame(0.03f, 0.04f, 0.09f);
    renderer.draw_3d_mesh(
        cam,
        verts.data(),
        static_cast<u32>(verts.size()),
        indices.data(),
        static_cast<u32>(indices.size()),
        {0.55f, 0.85f, -0.45f},
        lights,
        3u);
    renderer.draw_text_screen(
        16.0f,
        16.0f,
        2.0f,
        0.92f,
        0.98f,
        1.0f,
        1.0f,
        "GEAI DX11 3D + HDR BLOOM");
    renderer.end_frame();

    if (!renderer.save_png(out_path)) {
        renderer.shutdown();
        print_json_error("Failed to save PNG to: " + out_path);
        return 1;
    }

    const u32 triangles = static_cast<u32>(indices.size() / 3u);
    const bool used_warp = renderer.stats().used_warp;
    renderer.shutdown();

    std::cout << "{\"ok\":true"
              << ",\"command\":\"render-3d-demo\""
              << ",\"width\":" << width
              << ",\"height\":" << height
              << ",\"triangles\":" << triangles
              << ",\"point_lights\":3";
    if (!obj_path.empty()) {
        std::cout << ",\"obj\":\"" << json_escape(obj_path) << "\"";
    }
    std::cout << ",\"used_warp\":" << (used_warp ? "true" : "false")
              << ",\"out\":\"" << json_escape(out_path) << "\""
              << "}\n";
    return 0;
}

// ============================================================================
// Command: inspect-dll (ABI v4 Module Metadata & Conflict Inspector)
// ============================================================================

int cmd_inspect_dll(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    const std::string dll_path = argv[2];
    geai::module::ModuleHost host;
    std::string err;
    if (!host.load(dll_path, err)) {
        print_json_error(err);
        return 1;
    }

    const GeaiModuleExports* exp = host.exports();
    const auto& manifests = host.manifests();
    const geai::conflict::ConflictReport report = geai::conflict::analyze_manifests(
        manifests.empty() ? nullptr : manifests.data(),
        static_cast<u32>(manifests.size()));

    std::cout << "{\"ok\":" << (report.ok ? "true" : "false")
              << ",\"dll\":\"" << json_escape(dll_path) << "\""
              << ",\"api_version\":" << (exp ? exp->api_version : 0u)
              << ",\"module_name\":\"" << json_escape((exp && exp->module_name) ? exp->module_name : "") << "\""
              << ",\"system_count\":" << (exp ? exp->system_count : 0u)
              << ",\"manifests\":[";
    for (usize i = 0u; i < manifests.size(); ++i) {
        const auto& m = manifests[i];
        if (i > 0u) std::cout << ',';
        std::cout << "{\"name\":\"" << json_escape(m.name ? m.name : "") << "\""
                  << ",\"owner_agent\":\"" << json_escape(m.owner_agent ? m.owner_agent : "") << "\""
                  << ",\"phase\":\"" << geai::conflict::phase_name(m.phase) << "\""
                  << ",\"reads_mask\":\"" << format_hex_u64(m.reads_mask) << "\""
                  << ",\"writes_mask\":\"" << format_hex_u64(m.writes_mask) << "\""
                  << ",\"after\":";
        write_csv_json_array(std::cout, m.after_systems);
        std::cout << ",\"events_published\":";
        write_csv_json_array(std::cout, m.events_published);
        std::cout << ",\"events_subscribed\":";
        write_csv_json_array(std::cout, m.events_subscribed);
        std::cout << ",\"owned_files\":";
        write_csv_json_array(std::cout, m.owned_files);
        std::cout << '}';
    }
    std::cout << "],\"conflicts\":" << report.to_json() << "}\n";

    host.unload(nullptr);
    return report.ok ? 0 : 1;
}

// ============================================================================
// Command: benchmark (Headless Simulation Throughput & Memory Gate)
// ============================================================================

int cmd_benchmark(int argc, char** argv) {
    std::vector<std::string> dll_paths;
    u32 ticks = 3600u;
    std::string trace_out_path;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --ticks value (must be 1..10000000)");
                return 1;
            }
        } else if (arg == "--trace-out" && i + 1 < argc) {
            trace_out_path = argv[++i];
        } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else {
            dll_paths.emplace_back(arg);
        }
    }

    if (dll_paths.empty()) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    geai::module::MultiModuleOrchestrator orchestrator;
    std::string err;
    for (const auto& path : dll_paths) {
        if (!orchestrator.load_module(path, kModulePersistentBytes, err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(err);
            return 1;
        }
    }

    if (!orchestrator.finalize_schedule(err)) {
        orchestrator.unload_all(nullptr);
        print_json_error(err);
        return 1;
    }

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    capture.window_info.framebuffer_w = 640u;
    capture.window_info.framebuffer_h = 360u;
    capture.window_info.render_alpha = 1.0f;

    const int init_rc = orchestrator.init_all(ctx);
    if (init_rc != 0) {
        orchestrator.unload_all(&ctx);
        print_json_error("Module init_all returned non-zero status: " + std::to_string(init_rc));
        return 1;
    }

    std::vector<double> tick_times_us;
    tick_times_us.reserve(ticks);

    geai::trace::ChromeTraceWriter trace_writer;
    if (!trace_out_path.empty()) {
        trace_writer.reserve(static_cast<usize>(ticks) + 4u);
        trace_writer.add_metadata(1u, 1u, "process_name", "VirtualEngine");
        trace_writer.add_metadata(1u, 1u, "thread_name", "Simulation");
    }

    const auto wall_start = std::chrono::steady_clock::now();
    for (u32 t = 0u; t < ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = 0u;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();
        clear_host_error(&capture);

        const auto t0 = std::chrono::steady_clock::now();
        const int rc = orchestrator.tick_all(ctx);
        const auto t1 = std::chrono::steady_clock::now();
        const double dur_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        tick_times_us.push_back(dur_us);

        if (!trace_out_path.empty()) {
            const u64 start_us = static_cast<u64>(
                std::chrono::duration<double, std::micro>(t0 - wall_start).count());
            trace_writer.add_complete("sim_tick", "sim", start_us, static_cast<u64>(dur_us), 1u, 1u);
        }

        if (rc != 0) {
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }
    }
    const auto wall_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double ticks_per_sec = (total_ms > 1e-6) ? (static_cast<double>(ticks) * 1000.0 / total_ms) : 0.0;
    const ProfileStats prof = compute_profile_stats(tick_times_us);
    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const usize mem_current_bytes = geai::memory::MemoryTracker::instance().current_bytes();
    const std::string mem_json = geai::memory::MemoryTracker::instance().export_memory_stats_json();

    if (!trace_out_path.empty()) {
        const u64 end_us = static_cast<u64>(
            std::chrono::duration<double, std::micro>(wall_end - wall_start).count());
        trace_writer.add_counter("memory_live_bytes", "perf", end_us, "bytes",
                                 static_cast<double>(mem_current_bytes), 1u, 1u);
        std::string trace_err;
        if (!trace_writer.write_file(trace_out_path, trace_err)) {
            orchestrator.unload_all(&ctx);
            print_json_error(trace_err);
            return 1;
        }
    }

    orchestrator.unload_all(&ctx);

    const bool ok = (capture.anomalies == 0u);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"benchmark\""
              << ",\"ticks\":" << ticks
              << ",\"total_ms\":" << format_double(total_ms)
              << ",\"avg_us\":" << format_double(prof.avg_us)
              << ",\"p99_us\":" << format_double(prof.p99_us)
              << ",\"ticks_per_sec\":" << format_double(ticks_per_sec)
              << ",\"anomalies\":" << capture.anomalies
              << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
              << ",\"memory_stats\":" << mem_json;
    if (!trace_out_path.empty()) {
        std::cout << ",\"trace_out\":\"" << json_escape(trace_out_path) << "\""
                  << ",\"trace_events\":" << trace_writer.event_count();
    }
    std::cout << "}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command: context-dump (Low-Token Engine Telemetry & Schedule Dump)
// ============================================================================

int cmd_context_dump(int argc, char** argv) {
    std::vector<std::string> dll_paths;
    u32 ticks = 60u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u || ticks > kMaxTicks) {
                print_json_error("Invalid --ticks value (must be 1..10000000)");
                return 1;
            }
        } else if (arg.size() >= 2 && arg[0] == '-' && arg[1] == '-') {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else {
            dll_paths.emplace_back(arg);
        }
    }

    if (dll_paths.empty()) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    geai::module::MultiModuleOrchestrator orchestrator;
    std::string err;
    for (const auto& path : dll_paths) {
        if (!orchestrator.load_module(path, kModulePersistentBytes, err)) {
            orchestrator.unload_all(nullptr);
            print_json_error(err);
            return 1;
        }
    }

    if (!orchestrator.finalize_schedule(err)) {
        orchestrator.unload_all(nullptr);
        print_json_error(err);
        return 1;
    }

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    init_host_context(ctx, capture);
    capture.window_info.framebuffer_w = 640u;
    capture.window_info.framebuffer_h = 360u;
    capture.window_info.render_alpha = 1.0f;

    const int init_rc = orchestrator.init_all(ctx);
    if (init_rc != 0) {
        orchestrator.unload_all(&ctx);
        print_json_error("Module init_all returned non-zero status: " + std::to_string(init_rc));
        return 1;
    }

    for (u32 t = 0u; t < ticks; ++t) {
        ctx.prev_buttons = ctx.buttons;
        ctx.buttons = 0u;
        ctx.mouse_buttons = 0u;
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        capture.clear_frame();
        clear_host_error(&capture);

        const int rc = orchestrator.tick_all(ctx);
        if (rc != 0) {
            orchestrator.unload_all(&ctx);
            print_json_error("Module tick_all returned non-zero status: " + std::to_string(rc));
            return 1;
        }
    }

    const u64 state_hash = orchestrator.combined_state_hash(ctx);
    const auto& sched = orchestrator.schedule();
    const auto batches = orchestrator.compute_parallel_batches();
    const usize events_last_tick = orchestrator.events().size();
    const std::string mem_json = geai::memory::MemoryTracker::instance().export_memory_stats_json();

    std::cout << "{\"ok\":true"
              << ",\"command\":\"context-dump\""
              << ",\"modules\":[";
    for (usize i = 0u; i < dll_paths.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(dll_paths[i]) << '"';
    }
    std::cout << "],\"schedule\":[";
    for (usize i = 0u; i < sched.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(sched[i].name) << '"';
    }
    std::cout << "],\"parallel_batches\":" << batches.size()
              << ",\"tick\":" << ticks
              << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
              << ",\"anomalies\":" << capture.anomalies
              << ",\"events_last_tick\":" << events_last_tick
              << ",\"sfx_events\":" << capture.sfx_events
              << ",\"draw_stats\":{"
              << "\"quads\":" << (capture.quads.size() + capture.billboards_3d.size())
              << ",\"meshes_3d\":" << (capture.meshes_3d.size() + capture.meshes_3d_pbr.size() +
                                        capture.meshes_3d_pbr_v2.size() + capture.skinned_meshes_3d.size())
              << ",\"billboards_3d\":" << capture.billboards_3d.size()
              << ",\"lights_2d\":" << capture.lights.size()
              << ",\"lights_3d\":" << capture.lights_3d.size()
              << ",\"texts\":" << capture.texts.size()
              << ",\"ui_rects\":" << capture.ui_rects.size()
              << "}"
              << ",\"entities\":" << serialize_entities_meta_json(capture)
              << ",\"memory_stats\":" << mem_json
              << ",\"controls\":[\"F1:stats\",\"F2:context-window\",\"F3:debug\",\"F12:screenshot\",\"M:mute\"]"
              << "}\n";

    orchestrator.unload_all(&ctx);
    return 0;
}

}  // namespace geai::agent
