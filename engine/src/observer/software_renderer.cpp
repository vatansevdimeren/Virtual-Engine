#include "geai/observer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

#if GEAI_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace geai::observer {

namespace {

// Opens a file for binary writing. The path is UTF-8 on every platform.
std::FILE* open_for_write(const char* utf8_path) {
#if GEAI_PLATFORM_WINDOWS
    // fopen() would interpret the bytes in the ANSI code page and garble non-ASCII names.
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, nullptr, 0);
    if (length <= 0) {
        return nullptr;
    }
    std::vector<wchar_t> wide(static_cast<usize>(length));
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, wide.data(), length) != length) {
        return nullptr;
    }
    return _wfopen(wide.data(), L"wb");
#else
    return std::fopen(utf8_path, "wb");
#endif
}

Color brighten(Color c, u8 delta) noexcept {
    const auto add_clamp = [delta](u8 v) noexcept -> u8 {
        const u32 s = static_cast<u32>(v) + static_cast<u32>(delta);
        return static_cast<u8>(s > 255u ? 255u : s);
    };
    return Color{add_clamp(c.r), add_clamp(c.g), add_clamp(c.b)};
}

// Liang-Barsky: clips the segment to [lo_x, hi_x] x [lo_y, hi_y] keeping its slope.
// Returns false if the segment lies entirely outside.
bool clip_line(i32& x0, i32& y0, i32& x1, i32& y1, i32 lo_x, i32 lo_y, i32 hi_x, i32 hi_y) noexcept {
    const auto inside = [&](i32 x, i32 y) noexcept {
        return x >= lo_x && x <= hi_x && y >= lo_y && y <= hi_y;
    };
    if (inside(x0, y0) && inside(x1, y1)) {
        return true;
    }

    const f64 ox = static_cast<f64>(x0);
    const f64 oy = static_cast<f64>(y0);
    const f64 dx = static_cast<f64>(x1) - ox;
    const f64 dy = static_cast<f64>(y1) - oy;
    const f64 p[4] = {-dx, dx, -dy, dy};
    const f64 q[4] = {ox - lo_x, hi_x - ox, oy - lo_y, hi_y - oy};
    f64 t0 = 0.0;
    f64 t1 = 1.0;
    for (int i = 0; i < 4; ++i) {
        if (p[i] == 0.0) {
            if (q[i] < 0.0) {
                return false;
            }
        } else if (p[i] < 0.0) {
            t0 = std::max(t0, q[i] / p[i]);
        } else {
            t1 = std::min(t1, q[i] / p[i]);
        }
    }
    if (t0 > t1) {
        return false;
    }
    x0 = static_cast<i32>(std::lround(ox + t0 * dx));
    y0 = static_cast<i32>(std::lround(oy + t0 * dy));
    x1 = static_cast<i32>(std::lround(ox + t1 * dx));
    y1 = static_cast<i32>(std::lround(oy + t1 * dy));
    return true;
}

}  // namespace

Color SoftwareRenderer::tag_color(u32 tag) noexcept {
    switch (tag) {
        case ecs::TAG_PLAYER:
            return Color{50, 195, 255};
        case ecs::TAG_ENEMY:
            return Color{225, 65, 65};
        case ecs::TAG_WALL:
            return Color{110, 120, 138};
        case ecs::TAG_PROJECTILE:
            return Color{250, 220, 55};
        case ecs::TAG_HAZARD:
            return Color{245, 130, 30};
        case ecs::TAG_GOAL:
            return Color{55, 220, 115};
        case ecs::TAG_NONE:
        default:
            return Color{175, 145, 235};
    }
}

void SoftwareRenderer::clear(Color color) noexcept {
    const usize pixel_count = static_cast<usize>(width_) * static_cast<usize>(height_);
    for (usize i = 0; i < pixel_count; ++i) {
        const usize idx = i * 3u;
        framebuffer_[idx + 0u] = color.r;
        framebuffer_[idx + 1u] = color.g;
        framebuffer_[idx + 2u] = color.b;
    }
}

void SoftwareRenderer::set_pixel(i32 x, i32 y, Color color) noexcept {
    if (x < 0 || y < 0 || x >= static_cast<i32>(width_) || y >= static_cast<i32>(height_)) {
        return;
    }
    const usize idx = (static_cast<usize>(y) * static_cast<usize>(width_) + static_cast<usize>(x)) * 3u;
    framebuffer_[idx + 0u] = color.r;
    framebuffer_[idx + 1u] = color.g;
    framebuffer_[idx + 2u] = color.b;
}

void SoftwareRenderer::fill_rect(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept {
    if (x0 > x1) {
        std::swap(x0, x1);
    }
    if (y0 > y1) {
        std::swap(y0, y1);
    }

    const i32 min_x = std::max(0, x0);
    const i32 max_x = std::min(static_cast<i32>(width_) - 1, x1);
    const i32 min_y = std::max(0, y0);
    const i32 max_y = std::min(static_cast<i32>(height_) - 1, y1);

    if (min_x > max_x || min_y > max_y) {
        return;
    }

    for (i32 y = min_y; y <= max_y; ++y) {
        const usize row = static_cast<usize>(y) * static_cast<usize>(width_);
        for (i32 x = min_x; x <= max_x; ++x) {
            const usize idx = (row + static_cast<usize>(x)) * 3u;
            framebuffer_[idx + 0u] = color.r;
            framebuffer_[idx + 1u] = color.g;
            framebuffer_[idx + 2u] = color.b;
        }
    }
}

void SoftwareRenderer::draw_rect_outline(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept {
    if (x0 > x1) {
        std::swap(x0, x1);
    }
    if (y0 > y1) {
        std::swap(y0, y1);
    }
    // Walk only the on-screen part; a huge entity may span billions of pixels.
    const i32 min_x = std::max(0, x0);
    const i32 max_x = std::min(static_cast<i32>(width_) - 1, x1);
    const i32 min_y = std::max(0, y0);
    const i32 max_y = std::min(static_cast<i32>(height_) - 1, y1);
    for (i32 x = min_x; x <= max_x; ++x) {
        set_pixel(x, y0, color);
        set_pixel(x, y1, color);
    }
    for (i32 y = min_y; y <= max_y; ++y) {
        set_pixel(x0, y, color);
        set_pixel(x1, y, color);
    }
}

void SoftwareRenderer::draw_line(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept {
    // Clip far-away endpoints to avoid excessive stepping on huge velocity vectors.
    const i32 pad = 64;
    if (!clip_line(x0, y0, x1, y1, -pad, -pad,
                   static_cast<i32>(width_) + pad, static_cast<i32>(height_) + pad)) {
        return;
    }

    const i32 dx = std::abs(x1 - x0);
    const i32 dy = -std::abs(y1 - y0);
    const i32 sx = (x0 < x1) ? 1 : -1;
    const i32 sy = (y0 < y1) ? 1 : -1;
    i32 err = dx + dy;

    for (;;) {
        set_pixel(x0, y0, color);
        if (x0 == x1 && y0 == y1) {
            break;
        }
        const i32 e2 = 2 * err;
        if (e2 >= dy) {
            if (x0 == x1) {
                break;
            }
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            if (y0 == y1) {
                break;
            }
            err += dx;
            y0 += sy;
        }
    }
}

void SoftwareRenderer::draw_cross(i32 cx, i32 cy, i32 radius, Color color) noexcept {
    for (i32 d = -radius; d <= radius; ++d) {
        set_pixel(cx + d, cy, color);
        set_pixel(cx, cy + d, color);
    }
}

bool SoftwareRenderer::render(const ecs::World& world,
                              const RenderConfig& config,
                              const physics::CollisionEventBuffer* collisions) {
    if (!world.is_initialized() || config.width == 0u || config.height == 0u ||
        config.width > kMaxDimension || config.height > kMaxDimension ||
        static_cast<u64>(config.width) * static_cast<u64>(config.height) > kMaxPixels) {
        return false;
    }

    const f32 view_w = config.viewport.max.x - config.viewport.min.x;
    const f32 view_h = config.viewport.max.y - config.viewport.min.y;
    if (!(view_w > 0.0f) || !(view_h > 0.0f) || !std::isfinite(view_w) || !std::isfinite(view_h)) {
        return false;
    }

    width_ = config.width;
    height_ = config.height;
    framebuffer_.resize(static_cast<usize>(width_) * static_cast<usize>(height_) * 3u);
    clear(config.background);

    const f32 scale_x = static_cast<f32>(width_) / view_w;
    const f32 scale_y = static_cast<f32>(height_) / view_h;

    auto world_to_screen_x = [&](f32 wx) noexcept -> i32 {
        return floor_to_i32_saturated((wx - config.viewport.min.x) * scale_x);
    };
    auto world_to_screen_y = [&](f32 wy) noexcept -> i32 {
        const f32 ny = (wy - config.viewport.min.y) * scale_y;
        return static_cast<i32>(height_) - 1 - floor_to_i32_saturated(ny);
    };

    // 1. Optional background coordinate grid
    if (config.draw_grid && config.grid_spacing > 0.0f && std::isfinite(config.grid_spacing)) {
        // Lines sit at integer multiples of the spacing. Counting them (instead of accumulating a
        // float) always terminates; an axis with more lines than pixels would be a solid fill, so
        // its grid is skipped.
        const f64 step = static_cast<f64>(config.grid_spacing);
        const auto for_each_line = [step](f32 lo, f32 hi, u32 pixels, auto&& draw) {
            const f64 first = std::ceil(static_cast<f64>(lo) / step);
            const f64 line_count = std::floor(static_cast<f64>(hi) / step) - first + 1.0;
            if (!(line_count >= 1.0) || line_count > static_cast<f64>(pixels)) {
                return;
            }
            const u32 n = static_cast<u32>(line_count);
            for (u32 i = 0; i < n; ++i) {
                draw(static_cast<f32>((first + static_cast<f64>(i)) * step));
            }
        };
        for_each_line(config.viewport.min.x, config.viewport.max.x, width_, [&](f32 gx) {
            // A line exactly on the viewport's far edge belongs to the last pixel column.
            const i32 sx = std::min(world_to_screen_x(gx), static_cast<i32>(width_) - 1);
            const Color col = (std::abs(gx) < 1e-4f) ? brighten(config.grid_color, 25) : config.grid_color;
            draw_line(sx, 0, sx, static_cast<i32>(height_) - 1, col);
        });
        for_each_line(config.viewport.min.y, config.viewport.max.y, height_, [&](f32 gy) {
            const i32 sy = std::max(world_to_screen_y(gy), 0);
            const Color col = (std::abs(gy) < 1e-4f) ? brighten(config.grid_color, 25) : config.grid_color;
            draw_line(0, sy, static_cast<i32>(width_) - 1, sy, col);
        });
    }

    // 2. Draw entities (colored filled AABBs + bright outlines)
    const u32 count = world.entity_count();
    const auto& tr = world.transforms();
    const auto& vel = world.velocities();
    const auto& col = world.colliders();
    const auto& tags = world.tags();

    for (u32 i = 0; i < count; ++i) {
        const f32 px = tr.pos_x[i];
        const f32 py = tr.pos_y[i];
        const f32 hw = col.half_w[i];
        const f32 hh = col.half_h[i];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(hw) || !std::isfinite(hh)) {
            continue;
        }

        const i32 x0 = world_to_screen_x(px - hw);
        const i32 x1 = world_to_screen_x(px + hw);
        const i32 y0 = world_to_screen_y(py + hh);
        const i32 y1 = world_to_screen_y(py - hh);

        const Color fill_col = tag_color(tags.tag[i]);
        const Color border_col = brighten(fill_col, 45);
        fill_rect(x0, y0, x1, y1, fill_col);
        draw_rect_outline(x0, y0, x1, y1, border_col);
    }

    // 3. Draw velocity vectors for dynamic entities
    if (config.draw_velocities) {
        const Color vel_color{255, 255, 160};
        for (u32 i = 0; i < count; ++i) {
            if (col.is_static[i] != 0u) {
                continue;
            }
            const f32 px = tr.pos_x[i];
            const f32 py = tr.pos_y[i];
            const f32 vx = vel.vel_x[i];
            const f32 vy = vel.vel_y[i];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(vx) || !std::isfinite(vy)) {
                continue;
            }
            if (vx * vx + vy * vy < 1e-6f) {
                continue;
            }
            const i32 sx0 = world_to_screen_x(px);
            const i32 sy0 = world_to_screen_y(py);
            const i32 sx1 = world_to_screen_x(px + vx * config.velocity_scale);
            const i32 sy1 = world_to_screen_y(py + vy * config.velocity_scale);
            draw_line(sx0, sy0, sx1, sy1, vel_color);
            draw_cross(sx1, sy1, 1, Color{255, 255, 255});
        }
    }

    // 4. Draw collision highlights
    if (config.draw_collisions && collisions != nullptr && collisions->events != nullptr) {
        const Color highlight_box{255, 50, 220};
        const Color contact_color{255, 240, 40};

        auto highlight_entity = [&](EntityId id) {
            u32 dense_idx = ecs::kInvalidIndex;
            if (!world.try_get_dense_index(id, dense_idx)) {
                return;
            }
            const f32 px = tr.pos_x[dense_idx];
            const f32 py = tr.pos_y[dense_idx];
            const f32 hw = col.half_w[dense_idx];
            const f32 hh = col.half_h[dense_idx];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(hw) || !std::isfinite(hh)) {
                return;
            }
            const i32 x0 = world_to_screen_x(px - hw) - 1;
            const i32 x1 = world_to_screen_x(px + hw) + 1;
            const i32 y0 = world_to_screen_y(py + hh) - 1;
            const i32 y1 = world_to_screen_y(py - hh) + 1;
            draw_rect_outline(x0, y0, x1, y1, highlight_box);
        };

        for (u32 i = 0; i < collisions->count; ++i) {
            const auto& ev = collisions->events[i];
            highlight_entity(ev.entity_a);
            highlight_entity(ev.entity_b);

            if (std::isfinite(ev.contact_point.x) && std::isfinite(ev.contact_point.y)) {
                const i32 cx = world_to_screen_x(ev.contact_point.x);
                const i32 cy = world_to_screen_y(ev.contact_point.y);
                draw_cross(cx, cy, 3, contact_color);
            }
        }
    }

    return true;
}

bool SoftwareRenderer::write_ppm(const char* file_path) const {
    if (file_path == nullptr || file_path[0] == '\0' || width_ == 0u || height_ == 0u ||
        framebuffer_.size() != static_cast<usize>(width_) * static_cast<usize>(height_) * 3u) {
        return false;
    }

    std::FILE* fp = open_for_write(file_path);
    if (fp == nullptr) {
        return false;
    }

    const int header_written = std::fprintf(fp, "P6\n%u %u\n255\n", width_, height_);
    if (header_written <= 0) {
        std::fclose(fp);
        return false;
    }

    const usize written = std::fwrite(framebuffer_.data(), 1u, framebuffer_.size(), fp);
    const int close_rc = std::fclose(fp);
    return (written == framebuffer_.size()) && (close_rc == 0);
}

}  // namespace geai::observer
