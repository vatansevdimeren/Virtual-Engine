#include "geai/audio_output.hpp"

#include <algorithm>
#include <atomic>
#include <system_error>
#include <thread>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    // Need windows.h
    #include <audioclient.h>
    #include <avrt.h>
    #include <mmdeviceapi.h>
#endif

namespace geai::platform {

#if defined(_WIN32)

namespace {

constexpr u32 kChannels = 2u;
constexpr u32 kQueueMs = 30u;       // Sound waiting in the device: the delay, and the reserve against gaps
constexpr DWORD kRetryMs = 1000u;
constexpr DWORD kSilentStepMs = 10u;
constexpr u32 kScratchFrames = 512u;

// Owns one reference to a COM object.
template <typename T>
class Com {
public:
    Com() = default;
    ~Com() {
        if (object_ != nullptr) {
            object_->Release();
        }
    }
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;

    T* operator->() const noexcept { return object_; }
    T* get() const noexcept { return object_; }
    T** put() noexcept { return &object_; }
    void** put_void() noexcept { return reinterpret_cast<void**>(&object_); }

private:
    T* object_ = nullptr;
};

i64 clock_now() noexcept {
    LARGE_INTEGER t{};
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}

i64 clock_frequency() noexcept {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    return f.QuadPart;
}

// Sets an event when the user picks another default device. Lives as long as the thread, so it does
// not count references.
class DeviceListener final : public IMMNotificationClient {
public:
    explicit DeviceListener(HANDLE changed) noexcept : changed_(changed) {}

    ULONG STDMETHODCALLTYPE AddRef() override { return 1u; }
    ULONG STDMETHODCALLTYPE Release() override { return 1u; }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (out == nullptr) {
            return E_POINTER;
        }
        if (id == __uuidof(IUnknown) || id == __uuidof(IMMNotificationClient)) {
            *out = static_cast<IMMNotificationClient*>(this);
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    HRESULT STDMETHODCALLTYPE OnDefaultDeviceChanged(EDataFlow flow, ERole role, LPCWSTR) override {
        if (flow == eRender && role == eConsole) {
            SetEvent(changed_);
        }
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE OnDeviceStateChanged(LPCWSTR, DWORD) override {
        SetEvent(changed_);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE OnDeviceAdded(LPCWSTR) override {
        SetEvent(changed_);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE OnDeviceRemoved(LPCWSTR) override {
        SetEvent(changed_);
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE OnPropertyValueChanged(LPCWSTR, const PROPERTYKEY) override { return S_OK; }

private:
    HANDLE changed_;
};

}  // namespace

struct AudioOutput::Impl {
    enum class End { Stopped, Changed, Lost };

    audio::Mixer* mixer = nullptr;
    HANDLE stop = nullptr;       // Manual reset: stays set until the next open()
    HANDLE changed = nullptr;
    HANDLE wanted = nullptr;     // Set by the device when it needs more sound
    std::atomic<bool> has_device{false};
    std::atomic_flag callback_lock{};
    PostMixFn post_mix = nullptr;
    void* post_mix_user = nullptr;
    std::thread thread;
    i64 silent_since = 0;        // Up to when the mixer was rendered without a device
    i16 scratch[kScratchFrames * kChannels]{};

    void acquire_callback_lock() noexcept {
        u32 spins = 0u;
        while (callback_lock.test_and_set(std::memory_order_acquire)) {
            if (++spins < 64u) {
                YieldProcessor();
            } else {
                std::this_thread::yield();
            }
        }
    }

    void invoke_post_mix(i16* stereo_pcm, usize sample_count) noexcept {
        acquire_callback_lock();
        const PostMixFn fn = post_mix;
        void* const user = post_mix_user;
        if (fn != nullptr) {
            fn(user, stereo_pcm, sample_count);
        }
        callback_lock.clear(std::memory_order_release);
    }

    ~Impl() {
        for (const HANDLE event : {stop, changed, wanted}) {
            if (event != nullptr) {
                CloseHandle(event);
            }
        }
    }

    bool init() noexcept {
        stop = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        changed = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        wanted = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        return stop != nullptr && changed != nullptr && wanted != nullptr;
    }

    void run() noexcept {
        const HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(com) && com != RPC_E_CHANGED_MODE) {
            return;
        }
        DWORD task_index = 0u;
        const HANDLE task = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_index);
        if (task == nullptr) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
        silent_since = clock_now();
        for (;;) {
            const i64 start = clock_now();
            const End end = play();
            if (has_device.exchange(false)) {
                silent_since = clock_now();
            }
            if (end == End::Stopped) {
                break;
            }
            // Unplugged headphones: the next device is usually there at once. One that fails again
            // and again must wait.
            const bool worked = clock_now() - start >= clock_frequency();
            if (stay_silent(end == End::Changed || worked ? kSilentStepMs : kRetryMs)) {
                break;
            }
        }
        if (task != nullptr) {
            AvRevertMmThreadCharacteristics(task);
        }
        if (SUCCEEDED(com)) {
            CoUninitialize();
        }
    }

    // Renders in real time for nobody. Returns true if the thread must end.
    bool stay_silent(DWORD ms) noexcept {
        const i64 frequency = clock_frequency();
        const i64 end = clock_now() + frequency * ms / 1000;
        for (;;) {
            const HANDLE wait_events[2] = {stop, changed};
            const DWORD which = WaitForMultipleObjects(2u, wait_events, FALSE, kSilentStepMs);
            if (which == WAIT_OBJECT_0) {
                return true;
            }
            if (which == WAIT_OBJECT_0 + 1u) {
                return false;
            }
            const i64 now = clock_now();
            silent_since = std::max(silent_since, now - frequency);  // The computer slept
            u32 frames = static_cast<u32>((now - silent_since) * audio::kSampleRate / frequency);
            silent_since += static_cast<i64>(frames) * frequency / audio::kSampleRate;
            while (frames > 0u) {
                const u32 n = std::min(frames, kScratchFrames);
                const usize samples = static_cast<usize>(n) * kChannels;
                mixer->render(std::span<i16>(scratch, samples));
                invoke_post_mix(scratch, samples);
                frames -= n;
            }
            if (now >= end) {
                return false;
            }
        }
    }

    // Plays until something ends it.
    End play() noexcept {
        ResetEvent(changed);
        ResetEvent(wanted);
        Com<IMMDeviceEnumerator> devices;
        if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator),
                                    devices.put_void()))) {
            return End::Lost;
        }
        DeviceListener listener(changed);
        const bool listening = SUCCEEDED(devices->RegisterEndpointNotificationCallback(&listener));
        const End end = play_on_default(devices.get());
        if (listening) {
            devices->UnregisterEndpointNotificationCallback(&listener);  // Waits for a running callback
        }
        return end;
    }

    End play_on_default(IMMDeviceEnumerator* devices) noexcept {
        Com<IMMDevice> device;
        Com<IAudioClient> client;
        if (FAILED(devices->GetDefaultAudioEndpoint(eRender, eConsole, device.put())) ||
            FAILED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, client.put_void()))) {
            return End::Lost;
        }

        WAVEFORMATEX format{};
        format.wFormatTag = WAVE_FORMAT_PCM;
        format.nChannels = static_cast<WORD>(kChannels);
        format.nSamplesPerSec = audio::kSampleRate;
        format.wBitsPerSample = 16;
        format.nBlockAlign = static_cast<WORD>(kChannels * sizeof(i16));
        format.nAvgBytesPerSec = audio::kSampleRate * format.nBlockAlign;
        // Windows converts to whatever the device uses.
        constexpr DWORD kFlags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                                 AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY | AUDCLNT_STREAMFLAGS_NOPERSIST;
        constexpr REFERENCE_TIME kDuration = static_cast<REFERENCE_TIME>(kQueueMs) * 10000;  // In 100 ns
        Com<IAudioRenderClient> output;
        UINT32 capacity = 0u;
        if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, kFlags, kDuration, 0, &format, nullptr)) ||
            FAILED(client->SetEventHandle(wanted)) || FAILED(client->GetBufferSize(&capacity)) ||
            FAILED(client->GetService(__uuidof(IAudioRenderClient), output.put_void()))) {
            return End::Lost;
        }

        // Some devices make the buffer much larger than asked for. Never keep more in it than needed.
        REFERENCE_TIME period = 0;
        if (FAILED(client->GetDevicePeriod(&period, nullptr))) {
            period = 0;
        }
        const u64 queue = static_cast<u64>(std::max<REFERENCE_TIME>(kDuration, 2 * period)) * audio::kSampleRate / 10000000u;
        const u32 target = static_cast<u32>(std::min<u64>(queue, capacity));

        if (!fill(client.get(), output.get(), target) || FAILED(client->Start())) {
            return End::Lost;
        }
        has_device.store(true);
        const HANDLE events[3] = {stop, changed, wanted};
        End end = End::Lost;
        for (;;) {
            const DWORD which = WaitForMultipleObjects(3u, events, FALSE, kRetryMs);
            if (which == WAIT_OBJECT_0) {
                end = End::Stopped;
                break;
            }
            if (which == WAIT_OBJECT_0 + 1u) {
                end = End::Changed;
                break;
            }
            // Silence from the device for a second also means that it is gone.
            if (which != WAIT_OBJECT_0 + 2u || !fill(client.get(), output.get(), target)) {
                break;
            }
        }
        client->Stop();
        return end;
    }

    bool fill(IAudioClient* client, IAudioRenderClient* output, u32 target) noexcept {
        UINT32 queued = 0u;
        if (FAILED(client->GetCurrentPadding(&queued))) {
            return false;
        }
        if (queued >= target) {
            return true;
        }
        const UINT32 frames = target - queued;
        BYTE* data = nullptr;
        if (FAILED(output->GetBuffer(frames, &data)) || data == nullptr) {
            return false;
        }
        i16* const pcm = reinterpret_cast<i16*>(data);
        const usize samples = static_cast<usize>(frames) * kChannels;
        mixer->render(std::span<i16>(pcm, samples));
        invoke_post_mix(pcm, samples);
        return SUCCEEDED(output->ReleaseBuffer(frames, 0u));
    }
};

AudioOutput::AudioOutput() = default;
AudioOutput::~AudioOutput() {
    close();
}

bool AudioOutput::open(audio::Mixer& mixer) {
    if (impl_ != nullptr) {
        return false;
    }
    auto impl = std::make_unique<Impl>();
    if (!impl->init()) {
        return false;
    }
    impl->mixer = &mixer;
    impl->post_mix = post_mix_;
    impl->post_mix_user = post_mix_user_;
    try {
        impl->thread = std::thread([p = impl.get()] { p->run(); });
    } catch (const std::system_error&) {
        return false;
    }
    impl_ = std::move(impl);
    return true;
}

void AudioOutput::close() noexcept {
    if (impl_ != nullptr) {
        SetEvent(impl_->stop);
        impl_->thread.join();
        impl_.reset();
    }
}

bool AudioOutput::is_open() const noexcept {
    return impl_ != nullptr;
}

bool AudioOutput::has_device() const noexcept {
    return impl_ != nullptr && impl_->has_device.load();
}

void AudioOutput::reconnect() noexcept {
    if (impl_ != nullptr) {
        SetEvent(impl_->changed);
    }
}

void AudioOutput::set_post_mix_callback(PostMixFn fn, void* user) noexcept {
    post_mix_ = fn;
    post_mix_user_ = user;
    if (impl_ != nullptr) {
        impl_->acquire_callback_lock();
        impl_->post_mix = fn;
        impl_->post_mix_user = user;
        impl_->callback_lock.clear(std::memory_order_release);
    }
}

#else  // !_WIN32

struct AudioOutput::Impl {};

AudioOutput::AudioOutput() = default;
AudioOutput::~AudioOutput() = default;
bool AudioOutput::open(audio::Mixer&) { return false; }
void AudioOutput::close() noexcept {}
bool AudioOutput::is_open() const noexcept { return false; }
bool AudioOutput::has_device() const noexcept { return false; }
void AudioOutput::reconnect() noexcept {}
void AudioOutput::set_post_mix_callback(PostMixFn fn, void* user) noexcept {
    post_mix_ = fn;
    post_mix_user_ = user;
}

#endif

}  // namespace geai::platform
