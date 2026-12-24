#pragma once

#include "geai/game.hpp"
#include "geai/observer.hpp"

#include <string_view>

namespace geai::game {

// ============================================================================
// Game view: draws the state of a GameRuntime into the CPU framebuffer
//
// The picture depends only on the game, the frame size and, if given, an EffectsLayer. After the
// first frame of a given size, drawing performs no heap allocations.
// ============================================================================

struct Camera {
    Vec2 center{};
    f32 scale = 1.0f;  // Pixels per unit
    u32 width = 0u;
    u32 height = 0u;

    Vec2 to_screen(Vec2 world) const noexcept;
    Vec2 to_world(f32 pixel_x, f32 pixel_y) const noexcept;
};

// Particles, shaking, flashes and floating texts. It is fed by the effects of the game's ticks and
// never influences the game: a game without it runs the same way. No heap allocations.
class EffectsLayer {
public:
    void clear() noexcept;
    // Call once after every GameRuntime::tick().
    void update(const GameRuntime& game) noexcept;

    Vec2 shake() const noexcept;  // Offset of the camera in units
    void draw_world(observer::SoftwareRenderer& canvas, const Camera& camera, const GameRuntime& game) const noexcept;
    void draw_flash(observer::SoftwareRenderer& canvas, const Camera& camera) const noexcept;
    u32 particle_count() const noexcept;

private:
    struct Particle {
        Vec2 position{};
        Vec2 velocity{};
        f32 gravity = 0.0f;
        f32 size = 0.1f;
        u32 ticks = 0u;           // Left to live, 0 = unused
        u32 total = 1u;
        observer::Color color{};
        bool smoke = false;
    };
    struct Popup {
        Vec2 position{};
        u32 ticks = 0u;
        u32 total = 1u;
        observer::Color color{};
        char text[256]{};         // Filled in when it appears
        u32 length = 0u;
    };
    void burst(const Effect& effect, f32 gravity) noexcept;

    static constexpr u32 kParticles = 512u;
    static constexpr u32 kPopups = 16u;
    Particle particles_[kParticles]{};
    Popup popups_[kPopups]{};
    u32 next_particle_ = 0u;
    u32 next_popup_ = 0u;
    u32 shake_ticks_ = 0u;
    u32 shake_total_ = 1u;
    f32 shake_strength_ = 0.0f;
    u32 flash_ticks_ = 0u;
    u32 flash_total_ = 1u;
    observer::Color flash_color_{};
    PCG32 rng_{};
};

// Shows what the camera mode of the level says, without showing more of the outside of the level than
// necessary.
Camera compute_camera(const GameRuntime& game, u32 width, u32 height) noexcept;

// Draws world, HUD, messages, and the end screen. Returns false if the frame size is not usable.
// Without texts only the world, e.g. behind a menu.
bool draw_game(observer::SoftwareRenderer& canvas, const GameRuntime& game, u32 width, u32 height,
               const EffectsLayer* effects = nullptr, bool texts = true);

// Draws only the world, seen through any camera; its size is that of the picture.
bool draw_level(observer::SoftwareRenderer& canvas, const GameRuntime& game, const Camera& camera,
                const EffectsLayer* effects = nullptr);

// Draws boxes, directions and some numbers over the picture, for finding faults in a game.
void draw_debug(observer::SoftwareRenderer& canvas, const GameRuntime& game, u32 width, u32 height) noexcept;

// Draws lines centered around x, broken at spaces to fit max_width pixels. Returns the height used.
i32 draw_text_block(observer::SoftwareRenderer& canvas, i32 center_x, i32 top, i32 max_width, i32 scale,
                    std::string_view text, observer::Color color) noexcept;
i32 text_block_height(i32 max_width, i32 scale, std::string_view text) noexcept;

}  // namespace geai::game
