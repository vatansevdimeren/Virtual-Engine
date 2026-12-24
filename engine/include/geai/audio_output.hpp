#pragma once

#include "geai/audio.hpp"

#include <memory>

namespace geai::platform {

// ============================================================================
// Speakers: plays an audio::Mixer on the default sound device (WASAPI, own thread, about 30 ms delay)
//
// Without a device, or while it is changed or unplugged, everything goes on silently: the mixer is
// still rendered in real time, so that old sounds do not pile up, and about once per second the
// device is looked for again. On other systems open() fails.
// ============================================================================

class AudioOutput {
public:
    AudioOutput();
    ~AudioOutput();
    AudioOutput(const AudioOutput&) = delete;
    AudioOutput& operator=(const AudioOutput&) = delete;

    // The mixer must live until close(). Returns at once, also without a sound device; false only if
    // it is open already or the thread cannot be started. Nothing is allocated while playing.
    bool open(audio::Mixer& mixer);
    void close() noexcept;
    bool is_open() const noexcept;

    // Whether a sound device is in use at the moment.
    bool has_device() const noexcept;

    // Connects to the default device anew. Happens by itself when the user chooses another one.
    void reconnect() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace geai::platform
