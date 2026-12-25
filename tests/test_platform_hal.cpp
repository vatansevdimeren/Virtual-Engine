#include "test_support.hpp"

#include "geai/platform_hal.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace {

using geai::f32;
using geai::f64;
using geai::u32;
using geai::u64;
using geai::usize;
using namespace geai::hal;

class MockWindowBackend final : public IWindowBackend {
public:
    bool create(const char* title, u32 w, u32 h) override {
        if (title == nullptr || w == 0u || h == 0u) {
            return false;
        }
        width_ = w;
        height_ = h;
        open_ = true;
        return true;
    }
    void destroy() override { open_ = false; }
    bool poll_events() override { return open_; }
    bool is_open() const override { return open_; }
    u32 width() const override { return width_; }
    u32 height() const override { return height_; }
    void* native_handle() const override { return nullptr; }

private:
    bool open_ = false;
    u32 width_ = 0u;
    u32 height_ = 0u;
};

class MockAudioBackend final : public IAudioBackend {
public:
    bool initialize(u32 sample_rate, u32 channels) override {
        if (sample_rate == 0u || channels == 0u) {
            return false;
        }
        sample_rate_ = sample_rate;
        channels_ = channels;
        initialized_ = true;
        return true;
    }
    void shutdown() override { initialized_ = false; }
    bool submit_pcm_f32(const f32* samples, usize frame_count) override {
        return initialized_ && samples != nullptr && frame_count > 0u;
    }
    bool is_initialized() const override { return initialized_; }
    u32 sample_rate() const override { return sample_rate_; }
    u32 channels() const override { return channels_; }

private:
    bool initialized_ = false;
    u32 sample_rate_ = 0u;
    u32 channels_ = 0u;
};

class MockRenderBackend final : public IRenderBackend {
public:
    RenderBackend type() const noexcept override { return RenderBackend::Software; }
    bool initialize(void* /*native_window_handle*/, u32 w, u32 h) override {
        if (w == 0u || h == 0u) {
            return false;
        }
        initialized_ = true;
        return true;
    }
    void shutdown() override { initialized_ = false; }
    void resize(u32 w, u32 h) override {
        (void)w;
        (void)h;
    }
    void begin_frame(f32 r, f32 g, f32 b, f32 a) override {
        (void)r;
        (void)g;
        (void)b;
        (void)a;
    }
    void end_frame(bool vsync) override { (void)vsync; }
    bool is_initialized() const override { return initialized_; }

private:
    bool initialized_ = false;
};

void test_compile_time_detection() {
    constexpr PlatformOS os = current_os();
    constexpr RenderBackend backend = default_render_backend();
    constexpr const char* name = platform_name();
    constexpr const char* ext = shared_lib_extension();

    static_assert(name != nullptr);
    static_assert(ext != nullptr);

#if defined(_WIN32) || defined(_WIN64)
    static_assert(os == PlatformOS::Windows);
    static_assert(backend == RenderBackend::DirectX11);
    CHECK(std::strcmp(name, "Windows") == 0);
    CHECK(std::strcmp(ext, ".dll") == 0);
#elif defined(__linux__)
    static_assert(os == PlatformOS::Linux);
    static_assert(backend == RenderBackend::Vulkan);
    CHECK(std::strcmp(name, "Linux") == 0);
    CHECK(std::strcmp(ext, ".so") == 0);
#elif defined(__APPLE__) && defined(__MACH__)
    static_assert(os == PlatformOS::MacOS);
    static_assert(backend == RenderBackend::Metal);
    CHECK(std::strcmp(name, "macOS") == 0);
    CHECK(std::strcmp(ext, ".dylib") == 0);
#else
    static_assert(os == PlatformOS::Unknown);
    static_assert(backend == RenderBackend::Software);
    CHECK(std::strcmp(name, "Unknown") == 0);
    CHECK(std::strcmp(ext, ".so") == 0);
#endif

    CHECK(std::strcmp(render_backend_name(backend), "Unknown") != 0);
}

void test_system_info() {
    const SystemInfo info = query_system_info();
    CHECK(info.os == current_os());
    CHECK(info.default_gpu == default_render_backend());
    CHECK(info.cpu_cores >= 1u);
    CHECK(info.page_size_bytes >= 4096u);
}

void test_high_res_clock() {
    const u64 t0_ns = HighResClock::now_ns();
    const f64 t0_sec = HighResClock::now_sec();

    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    const u64 t1_ns = HighResClock::now_ns();
    const f64 t1_sec = HighResClock::now_sec();

    CHECK(t1_ns >= t0_ns);
    CHECK(t1_ns > t0_ns);
    CHECK(t1_sec >= t0_sec);
    CHECK(t1_sec > t0_sec);

    const u64 t2_ns = HighResClock::now_ns();
    CHECK(t2_ns >= t1_ns);
}

void test_dynamic_library() {
    DynamicLibrary empty_lib;
    CHECK(!empty_lib.is_open());
    CHECK(!static_cast<bool>(empty_lib));
    CHECK(empty_lib.symbol("anything") == nullptr);

    std::string err;
    CHECK(!empty_lib.open("", err));
    CHECK(!err.empty());
    CHECK(!empty_lib.is_open());

    err.clear();
    CHECK(!empty_lib.open("geai_definitely_missing_library_12345.dll", err));
    CHECK(!err.empty());
    CHECK(!empty_lib.is_open());

#if defined(_WIN32) || defined(_WIN64)
    DynamicLibrary k32;
    err.clear();
    CHECK(k32.open("kernel32.dll", err));
    CHECK(err.empty());
    CHECK(k32.is_open());
    CHECK(k32.symbol("geai_no_such_symbol_xyz") == nullptr);
    CHECK(k32.symbol("") == nullptr);
    CHECK(k32.symbol(nullptr) == nullptr);

    void* raw_sym = k32.symbol("GetTickCount64");
    CHECK(raw_sym != nullptr);

    using GetTickCount64Fn = unsigned long long(__stdcall*)();
    const auto fn = reinterpret_cast<GetTickCount64Fn>(raw_sym);
    CHECK(fn() > 0ULL);

    // Move construction
    DynamicLibrary moved_ctor(std::move(k32));
    CHECK(!k32.is_open());
    CHECK(moved_ctor.is_open());
    CHECK(moved_ctor.symbol("GetTickCount64") == raw_sym);

    // Move assignment
    DynamicLibrary moved_assign;
    moved_assign = std::move(moved_ctor);
    CHECK(!moved_ctor.is_open());
    CHECK(moved_assign.is_open());
    CHECK(moved_assign.symbol("GetTickCount64") == raw_sym);

    moved_assign.close();
    CHECK(!moved_assign.is_open());
    CHECK(moved_assign.symbol("GetTickCount64") == nullptr);
#endif
}

void test_platform_paths() {
    const std::string exe_dir = PlatformPaths::executable_dir();
    CHECK(!exe_dir.empty());
    CHECK(exe_dir.find('\\') == std::string::npos);

    const std::string tmp_dir = PlatformPaths::temp_dir();
    CHECK(!tmp_dir.empty());
    CHECK(tmp_dir.find('\\') == std::string::npos);

    CHECK(PlatformPaths::join_normalized("C:\\games\\demo\\", "\\assets\\sprite.png") ==
          "C:/games/demo/assets/sprite.png");
    CHECK(PlatformPaths::join_normalized("a//b///", "///c\\d") == "a/b/c/d");
    CHECK(PlatformPaths::join_normalized("", "sub/file.txt") == "sub/file.txt");
    CHECK(PlatformPaths::join_normalized("root/dir", "") == "root/dir");
    CHECK(PlatformPaths::join_normalized("C:\\", "temp") == "C:/temp");
    CHECK(PlatformPaths::join_normalized("/", "tmp") == "/tmp");
}

void test_backend_interfaces() {
    std::unique_ptr<IWindowBackend> win = std::make_unique<MockWindowBackend>();
    CHECK(win->create("Test", 1280u, 720u));
    CHECK(win->is_open());
    CHECK(win->width() == 1280u);
    CHECK(win->height() == 720u);
    CHECK(win->poll_events());
    win->destroy();
    CHECK(!win->is_open());

    std::unique_ptr<IAudioBackend> audio = std::make_unique<MockAudioBackend>();
    CHECK(audio->initialize(48000u, 2u));
    CHECK(audio->is_initialized());
    CHECK(audio->sample_rate() == 48000u);
    CHECK(audio->channels() == 2u);
    const f32 samples[4] = {0.0f, 0.25f, -0.25f, 0.0f};
    CHECK(audio->submit_pcm_f32(samples, 2u));
    audio->shutdown();
    CHECK(!audio->is_initialized());

    std::unique_ptr<IRenderBackend> renderer = std::make_unique<MockRenderBackend>();
    CHECK(renderer->type() == RenderBackend::Software);
    CHECK(renderer->initialize(nullptr, 1280u, 720u));
    CHECK(renderer->is_initialized());
    renderer->resize(800u, 600u);
    renderer->begin_frame(0.0f, 0.0f, 0.0f, 1.0f);
    renderer->end_frame(true);
    renderer->shutdown();
    CHECK(!renderer->is_initialized());
}

}  // namespace

int main() {
    test_compile_time_detection();
    test_system_info();
    test_high_res_clock();
    test_dynamic_library();
    test_platform_paths();
    test_backend_interfaces();
    return ::test::finish("test_platform_hal");
}
