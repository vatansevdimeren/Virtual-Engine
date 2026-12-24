#include "geai/conflict_checker.hpp"
#include "geai/gpu_renderer.hpp"
#include "geai/memory.hpp"
#include "geai/module_api.h"
#include "geai/module_host.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#endif

namespace {

using geai::f32;
using geai::u32;
using geai::u64;
using geai::u8;

std::string json_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string format_hex_u64(u64 value) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(value));
    return std::string(buf);
}

void print_json_error(std::string_view message) {
    std::cout << "{\"ok\":false,\"error\":\"" << json_escape(message) << "\"}\n";
}

bool parse_u32_arg(const char* text, u32& out_value) {
    if (!text || text[0] == '\0' || text[0] == '-') {
        return false;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || parsed > 0xFFFFFFFFULL) {
        return false;
    }
    out_value = static_cast<u32>(parsed);
    return true;
}

bool read_text_file(const std::string& path, std::string& out_text, std::string& out_error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        out_error = "Failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (!file.good() && !file.eof()) {
        out_error = "Failed to read file: " + path;
        return false;
    }
    out_text = ss.str();
    return true;
}

void print_usage() {
    std::cout
        << "geai_agent - GameEngineForAI v2 CLI-First Agent Processor\n"
        << "\n"
        << "Usage:\n"
        << "  geai_agent verify-conflicts <manifest_dir>\n"
        << "  geai_agent module-run <dll_path> [--ticks N] [--frames K] [--debug]\n"
        << "                                   [--out strip.png] [--width W] [--height H] [--window]\n"
        << "  geai_agent render-3d-demo [--out demo3d.png] [--width W] [--height H]\n"
        << "  geai_agent check-shader <hlsl_file> [--entry main] [--profile ps_5_0]\n"
        << "  geai_agent --help\n";
}

// ============================================================================
// Frame Capture Callbacks for Hot-Reloadable Gameplay Modules
// ============================================================================

struct FrameCaptureBuffer {
    std::vector<geai::gpu::Quad2D> quads;
    std::vector<geai::gpu::PointLight2D> lights;
    std::vector<geai::gpu::DebugBox2D> debug_boxes;

    void clear() noexcept {
        quads.clear();
        lights.clear();
        debug_boxes.clear();
    }
};

void cb_emit_quad(void* user, const GeaiDrawQuad* q) {
    if (!user || !q) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    geai::gpu::Quad2D out{};
    out.x = q->x;
    out.y = q->y;
    out.w = q->w;
    out.h = q->h;
    out.rotation = q->rot;
    out.r = q->r;
    out.g = q->g;
    out.b = q->b;
    out.a = q->a;
    out.emissive = q->emissive;
    buf->quads.push_back(out);
}

void cb_emit_light(void* user, const GeaiPointLight* l) {
    if (!user || !l) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    geai::gpu::PointLight2D out{};
    out.x = l->x;
    out.y = l->y;
    out.radius = l->radius;
    out.intensity = l->intensity;
    out.r = l->r;
    out.g = l->g;
    out.b = l->b;
    buf->lights.push_back(out);
}

void cb_emit_debug_box(void* user, const GeaiDebugBox* b) {
    if (!user || !b) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    geai::gpu::DebugBox2D out{};
    out.min_x = b->min_x;
    out.min_y = b->min_y;
    out.max_x = b->max_x;
    out.max_y = b->max_y;
    out.r = b->r;
    out.g = b->g;
    out.b = b->b;
    buf->debug_boxes.push_back(out);
}

void cb_log_msg(void* /*user*/, const char* msg) {
    if (msg) {
        std::cerr << "[module] " << msg << '\n';
    }
}

// ============================================================================
// Command 1: verify-conflicts
// ============================================================================

int cmd_verify_conflicts(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <manifest_dir>");
        return 1;
    }
    const std::string dir = argv[2];
    std::vector<geai::conflict::AgentSystemSpec> specs;
    std::string err;
    if (!geai::conflict::load_manifest_directory(dir, specs, err)) {
        print_json_error(err);
        return 1;
    }
    const geai::conflict::ConflictReport report = geai::conflict::analyze_systems(specs);
    std::cout << report.to_json() << '\n';
    return report.ok ? 0 : 1;
}

// ============================================================================
// Win32 Interactive Window Helper (for module-run --window)
// ============================================================================

#if defined(_WIN32)
struct WindowState {
    bool should_close = false;
};

LRESULT CALLBACK agent_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTA*>(lp);
        SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return DefWindowProcA(hwnd, msg, wp, lp);
    }
    auto* state = reinterpret_cast<WindowState*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (msg == WM_CLOSE || msg == WM_DESTROY) {
        if (state) {
            state->should_close = true;
        }
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

u32 poll_win32_buttons() noexcept {
    u32 buttons = 0;
    if ((GetAsyncKeyState(VK_LEFT) & 0x8000) || (GetAsyncKeyState('A') & 0x8000)) {
        buttons |= GEAI_BTN_LEFT;
    }
    if ((GetAsyncKeyState(VK_RIGHT) & 0x8000) || (GetAsyncKeyState('D') & 0x8000)) {
        buttons |= GEAI_BTN_RIGHT;
    }
    if ((GetAsyncKeyState(VK_UP) & 0x8000) || (GetAsyncKeyState('W') & 0x8000)) {
        buttons |= GEAI_BTN_UP;
    }
    if ((GetAsyncKeyState(VK_DOWN) & 0x8000) || (GetAsyncKeyState('S') & 0x8000)) {
        buttons |= GEAI_BTN_DOWN;
    }
    if ((GetAsyncKeyState(VK_SPACE) & 0x8000) || (GetAsyncKeyState('J') & 0x8000)) {
        buttons |= GEAI_BTN_ACTION;
    }
    if ((GetAsyncKeyState(VK_SHIFT) & 0x8000) || (GetAsyncKeyState('K') & 0x8000)) {
        buttons |= GEAI_BTN_DASH;
    }
    return buttons;
}
#endif

// ============================================================================
// Command 2: module-run
// ============================================================================

int cmd_module_run(int argc, char** argv) {
    if (argc < 3) {
        print_json_error("Missing required argument: <dll_path>");
        return 1;
    }

    const std::string dll_path = argv[2];
    u32 ticks = 180u;
    u32 frames = 4u;
    u32 width = 640u;
    u32 height = 360u;
    bool debug = false;
    bool window_mode = false;
    std::string out_path = "strip.png";

    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--ticks" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], ticks) || ticks == 0u) {
                print_json_error("Invalid --ticks value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], frames) || frames == 0u) {
                print_json_error("Invalid --frames value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u) {
                print_json_error("Invalid --width value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u) {
                print_json_error("Invalid --height value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--debug") {
            debug = true;
        } else if (arg == "--window") {
            window_mode = true;
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    geai::module::ModuleHost host;
    std::string err;
    if (!host.load(dll_path, err)) {
        print_json_error(err);
        return 1;
    }

    const auto& manifests = host.manifests();
    const geai::conflict::ConflictReport conflict_report = geai::conflict::analyze_manifests(
        manifests.empty() ? nullptr : manifests.data(),
        static_cast<u32>(manifests.size()));
    if (!conflict_report.ok) {
        std::cout << conflict_report.to_json() << '\n';
        host.unload(nullptr);
        return 1;
    }

    constexpr geai::usize kPersistentBytes = 1024ULL * 1024ULL;  // 1 MiB
    geai::memory::LinearArena arena;
    if (!arena.init(kPersistentBytes, kPersistentBytes, geai::memory::MEM_GENERAL)) {
        host.unload(nullptr);
        print_json_error("Failed to allocate 1 MiB LinearArena for module persistent state");
        return 1;
    }
    std::memset(arena.base_ptr(), 0, kPersistentBytes);

    FrameCaptureBuffer capture;
    GeaiHostContext ctx{};
    ctx.api_version = GEAI_MODULE_API_VERSION;
    ctx.tick = 0u;
    ctx.dt = 1.0f / 60.0f;
    ctx.buttons = 0u;
    ctx.mouse_x = 0.0f;
    ctx.mouse_y = 0.0f;
    ctx.persistent_state = arena.base_ptr();
    ctx.persistent_capacity = kPersistentBytes;
    ctx.emit_quad = &cb_emit_quad;
    ctx.emit_light = &cb_emit_light;
    ctx.emit_debug_box = &cb_emit_debug_box;
    ctx.log_msg = &cb_log_msg;
    ctx.render_user = &capture;

    const GeaiModuleExports* exports = host.exports();
    if (exports && exports->on_init) {
        const int rc = exports->on_init(&ctx);
        if (rc != 0) {
            host.unload(&ctx);
            print_json_error("Module on_init returned non-zero status: " + std::to_string(rc));
            return 1;
        }
    }

    const std::string module_name = (exports && exports->module_name) ? exports->module_name : "";

    geai::gpu::Camera2D cam{};
    cam.center_x = 0.0f;
    cam.center_y = 0.0f;
    cam.view_height = 18.0f;
    cam.view_width = cam.view_height * (static_cast<f32>(width) / static_cast<f32>(height));

    if (window_mode) {
#if defined(_WIN32)
        const char* kClassName = "GeaiAgentWindowClass";
        HINSTANCE hinst = GetModuleHandleA(nullptr);
        WNDCLASSA wc{};
        wc.lpfnWndProc = &agent_wnd_proc;
        wc.hInstance = hinst;
        wc.lpszClassName = kClassName;
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        RegisterClassA(&wc);

        RECT rect{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
        AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

        WindowState win_state{};
        const std::string title = "geai_agent - " + (module_name.empty() ? dll_path : module_name);
        HWND hwnd = CreateWindowExA(
            0,
            kClassName,
            title.c_str(),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            nullptr,
            nullptr,
            hinst,
            &win_state);
        if (!hwnd) {
            UnregisterClassA(kClassName, hinst);
            host.unload(&ctx);
            print_json_error("Failed to create Win32 window");
            return 1;
        }

        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);

        geai::gpu::Dx11Renderer renderer;
        geai::gpu::GpuConfig cfg{};
        cfg.width = width;
        cfg.height = height;
        cfg.headless = false;
        cfg.native_hwnd = hwnd;
        cfg.prefer_warp = false;
        if (!renderer.init(cfg, err)) {
            DestroyWindow(hwnd);
            UnregisterClassA(kClassName, hinst);
            host.unload(&ctx);
            print_json_error(err);
            return 1;
        }

        LARGE_INTEGER freq{};
        LARGE_INTEGER last_counter{};
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&last_counter);
        const double target_frame_sec = 1.0 / 60.0;
        double accumulator = 0.0;

        u64 total_ticks = 0u;
        bool running = true;
        while (running && !win_state.should_close) {
            MSG msg{};
            while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageA(&msg);
                if (msg.message == WM_QUIT) {
                    running = false;
                }
            }
            if ((GetAsyncKeyState(VK_ESCAPE) & 0x8000) != 0) {
                running = false;
            }
            if (!running || win_state.should_close) {
                break;
            }

            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            const double elapsed =
                static_cast<double>(now.QuadPart - last_counter.QuadPart) / static_cast<double>(freq.QuadPart);
            last_counter = now;
            accumulator += elapsed;

            if (accumulator >= target_frame_sec) {
                accumulator = 0.0;

                if (total_ticks > 0u && (total_ticks % 30u) == 0u) {
                    std::string reload_err;
                    if (host.check_and_reload(&ctx, reload_err)) {
                        std::cerr << "[geai_agent] Hot-reloaded module (count="
                                  << host.reload_count() << ")\n";
                    } else if (!reload_err.empty()) {
                        std::cerr << "[geai_agent] Hot-reload failed: " << reload_err << '\n';
                    }
                }

                ctx.tick = total_ticks;
                ctx.dt = 1.0f / 60.0f;
                ctx.buttons = poll_win32_buttons();
                capture.clear();

                const GeaiModuleExports* cur = host.exports();
                if (cur && cur->on_tick) {
                    cur->on_tick(&ctx);
                }

                renderer.begin_frame();
                renderer.draw_2d_scene(
                    cam,
                    capture.quads.empty() ? nullptr : capture.quads.data(),
                    static_cast<u32>(capture.quads.size()),
                    capture.lights.empty() ? nullptr : capture.lights.data(),
                    static_cast<u32>(capture.lights.size()),
                    0.18f,
                    (debug && !capture.debug_boxes.empty()) ? capture.debug_boxes.data() : nullptr,
                    debug ? static_cast<u32>(capture.debug_boxes.size()) : 0u);
                renderer.present(true);
                ++total_ticks;
            } else {
                Sleep(1);
            }
        }

        const bool used_warp = renderer.stats().used_warp;
        const GeaiModuleExports* final_exports = host.exports();
        const u64 state_hash =
            (final_exports && final_exports->state_hash) ? final_exports->state_hash(&ctx) : 0ULL;

        renderer.shutdown();
        DestroyWindow(hwnd);
        UnregisterClassA(kClassName, hinst);
        host.unload(&ctx);

        std::cout << "{\"ok\":true"
                  << ",\"module\":\"" << json_escape(module_name) << "\""
                  << ",\"ticks\":" << total_ticks
                  << ",\"reloads\":" << host.reload_count()
                  << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
                  << ",\"used_warp\":" << (used_warp ? "true" : "false")
                  << ",\"window\":true"
                  << "}\n";
        return 0;
#else
        host.unload(&ctx);
        print_json_error("--window mode is only supported on Windows");
        return 1;
#endif
    }

    // Headless mode (default)
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = width;
    cfg.height = height;
    cfg.headless = true;
    cfg.native_hwnd = nullptr;
    cfg.prefer_warp = false;
    if (!renderer.init(cfg, err)) {
        host.unload(&ctx);
        print_json_error(err);
        return 1;
    }

    const u32 capture_count = frames < ticks ? frames : ticks;
    std::vector<u32> capture_ticks;
    capture_ticks.reserve(capture_count);
    if (capture_count == 1u || ticks == 1u) {
        capture_ticks.push_back(ticks - 1u);
    } else {
        for (u32 i = 0u; i < capture_count; ++i) {
            const u64 idx =
                (static_cast<u64>(i) * static_cast<u64>(ticks - 1u)) / static_cast<u64>(capture_count - 1u);
            capture_ticks.push_back(static_cast<u32>(idx));
        }
    }

    geai::gpu::KeyframeStrip strip;
    strip.init(width, height, capture_count);
    std::vector<u8> rgb24;
    std::size_t next_capture = 0u;

    for (u32 t = 0u; t < ticks; ++t) {
        ctx.tick = t;
        ctx.dt = 1.0f / 60.0f;
        ctx.buttons = 0u;
        capture.clear();

        if (exports && exports->on_tick) {
            const int rc = exports->on_tick(&ctx);
            if (rc != 0) {
                renderer.shutdown();
                host.unload(&ctx);
                print_json_error("Module on_tick returned non-zero status: " + std::to_string(rc));
                return 1;
            }
        }

        if (next_capture < capture_ticks.size() && t == capture_ticks[next_capture]) {
            renderer.begin_frame();
            renderer.draw_2d_scene(
                cam,
                capture.quads.empty() ? nullptr : capture.quads.data(),
                static_cast<u32>(capture.quads.size()),
                capture.lights.empty() ? nullptr : capture.lights.data(),
                static_cast<u32>(capture.lights.size()),
                0.18f,
                (debug && !capture.debug_boxes.empty()) ? capture.debug_boxes.data() : nullptr,
                debug ? static_cast<u32>(capture.debug_boxes.size()) : 0u);
            if (!renderer.readback_rgb24(rgb24)) {
                renderer.shutdown();
                host.unload(&ctx);
                print_json_error("Failed to read back GPU frame");
                return 1;
            }
            strip.push_frame(rgb24.data());
            ++next_capture;
        }
    }

    if (!strip.save_png(out_path)) {
        renderer.shutdown();
        host.unload(&ctx);
        print_json_error("Failed to save PNG strip to: " + out_path);
        return 1;
    }

    const bool used_warp = renderer.stats().used_warp;
    const u64 state_hash = (exports && exports->state_hash) ? exports->state_hash(&ctx) : 0ULL;

    renderer.shutdown();
    host.unload(&ctx);

    std::cout << "{\"ok\":true"
              << ",\"module\":\"" << json_escape(module_name) << "\""
              << ",\"ticks\":" << ticks
              << ",\"frames\":" << strip.frame_count()
              << ",\"state_hash\":\"" << format_hex_u64(state_hash) << "\""
              << ",\"used_warp\":" << (used_warp ? "true" : "false")
              << ",\"out\":\"" << json_escape(out_path) << "\""
              << "}\n";
    return 0;
}

// ============================================================================
// Command 3: render-3d-demo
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

        const f32 rnx = v.nx * c + v.nz * s;
        const f32 rnz = -v.nx * s + v.nz * c;
        out.nx = rnx;
        out.ny = v.ny;
        out.nz = rnz;
        dst_v.push_back(out);
    }

    for (u32 idx : src_i) {
        dst_i.push_back(base_index + idx);
    }
}

int cmd_render_3d_demo(int argc, char** argv) {
    std::string out_path = "demo3d.png";
    u32 width = 640u;
    u32 height = 360u;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], width) || width == 0u) {
                print_json_error("Invalid --width value (must be >= 1)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], height) || height == 0u) {
                print_json_error("Invalid --height value (must be >= 1)");
                return 1;
            }
        } else {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        }
    }

    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig cfg{};
    cfg.width = width;
    cfg.height = height;
    cfg.headless = true;
    std::string err;
    if (!renderer.init(cfg, err)) {
        print_json_error(err);
        return 1;
    }

    std::vector<geai::gpu::MeshVertex3D> verts;
    std::vector<u32> indices;

    // Ground plane
    std::vector<geai::gpu::MeshVertex3D> tmp_v;
    std::vector<u32> tmp_i;
    geai::gpu::build_plane_mesh(16.0f, 16.0f, 0.14f, 0.17f, 0.24f, tmp_v, tmp_i);
    append_transformed_mesh(verts, indices, tmp_v, tmp_i, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    // Pedestal base
    tmp_v.clear();
    tmp_i.clear();
    geai::gpu::build_cube_mesh(1.0f, 0.28f, 0.33f, 0.44f, tmp_v, tmp_i);
    append_transformed_mesh(verts, indices, tmp_v, tmp_i, 3.6f, 0.5f, 3.6f, 0.0f, 0.0f, 0.25f, 0.0f);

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

    geai::gpu::Camera3D cam{};
    cam.pos = {5.8f, 4.4f, -6.2f};
    cam.target = {0.0f, 1.6f, 0.0f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fov_deg = 52.0f;
    cam.near_z = 0.1f;
    cam.far_z = 100.0f;

    renderer.begin_frame(0.04f, 0.06f, 0.11f);
    renderer.draw_3d_mesh(
        cam,
        verts.data(),
        static_cast<u32>(verts.size()),
        indices.data(),
        static_cast<u32>(indices.size()),
        {0.55f, 0.85f, -0.45f});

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
              << ",\"used_warp\":" << (used_warp ? "true" : "false")
              << ",\"out\":\"" << json_escape(out_path) << "\""
              << "}\n";
    return 0;
}

// ============================================================================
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string_view cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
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

    print_json_error("Unknown command: " + std::string(cmd));
    return 1;
}
