#pragma once

#include "geai/image.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace geai::analytics {

// ============================================================================
// Thermal Color Ramp (Blue -> Cyan -> Yellow -> Red)
// ============================================================================

inline void thermal_color_rgb24(f32 t, u8& out_r, u8& out_g, u8& out_b) noexcept {
    if (!std::isfinite(t) || t <= 0.0f) {
        out_r = 0u;
        out_g = 0u;
        out_b = 255u;
        return;
    }
    if (t >= 1.0f) {
        out_r = 255u;
        out_g = 0u;
        out_b = 0u;
        return;
    }

    constexpr f32 kThird = 1.0f / 3.0f;
    constexpr f32 kTwoThirds = 2.0f / 3.0f;

    f32 r = 0.0f;
    f32 g = 0.0f;
    f32 b = 0.0f;

    if (t < kThird) {
        // Blue (0, 0, 1) -> Cyan (0, 1, 1)
        const f32 s = t * 3.0f;
        r = 0.0f;
        g = s;
        b = 1.0f;
    } else if (t < kTwoThirds) {
        // Cyan (0, 1, 1) -> Yellow (1, 1, 0)
        const f32 s = (t - kThird) * 3.0f;
        r = s;
        g = 1.0f;
        b = 1.0f - s;
    } else {
        // Yellow (1, 1, 0) -> Red (1, 0, 0)
        const f32 s = (t - kTwoThirds) * 3.0f;
        r = 1.0f;
        g = 1.0f - s;
        b = 0.0f;
    }

    auto to_u8 = [](f32 c) noexcept -> u8 {
        const f32 clamped = std::clamp(c, 0.0f, 1.0f);
        return static_cast<u8>(clamped * 255.0f + 0.5f);
    };

    out_r = to_u8(r);
    out_g = to_u8(g);
    out_b = to_u8(b);
}

// ============================================================================
// 2D Spatial Heatmap
// ============================================================================

class Heatmap2D {
public:
    static constexpr u32 kMaxGridDim = 4096u;

    Heatmap2D() = default;

    void init(u32 grid_w,
              u32 grid_h,
              f32 world_min_x,
              f32 world_min_y,
              f32 world_max_x,
              f32 world_max_y) {
        if (grid_w == 0u || grid_h == 0u || grid_w > kMaxGridDim || grid_h > kMaxGridDim) {
            width_ = 0u;
            height_ = 0u;
            cells_.clear();
            return;
        }

        if (!std::isfinite(world_min_x) || !std::isfinite(world_max_x)) {
            world_min_x = 0.0f;
            world_max_x = 1.0f;
        }
        if (!std::isfinite(world_min_y) || !std::isfinite(world_max_y)) {
            world_min_y = 0.0f;
            world_max_y = 1.0f;
        }

        if (world_max_x < world_min_x) {
            std::swap(world_min_x, world_max_x);
        }
        if (world_max_y < world_min_y) {
            std::swap(world_min_y, world_max_y);
        }
        if (world_max_x == world_min_x) {
            world_max_x = world_min_x + 1.0f;
        }
        if (world_max_y == world_min_y) {
            world_max_y = world_min_y + 1.0f;
        }

        width_ = grid_w;
        height_ = grid_h;
        min_x_ = world_min_x;
        min_y_ = world_min_y;
        max_x_ = world_max_x;
        max_y_ = world_max_y;

        const usize total_cells = static_cast<usize>(width_) * static_cast<usize>(height_);
        cells_.assign(total_cells, 0.0f);
    }

    void record(f32 world_x, f32 world_y, f32 weight = 1.0f) noexcept {
        if (width_ == 0u || height_ == 0u) {
            return;
        }
        if (!std::isfinite(world_x) || !std::isfinite(world_y) || !std::isfinite(weight) ||
            weight <= 0.0f) {
            return;
        }
        if (world_x < min_x_ || world_x > max_x_ || world_y < min_y_ || world_y > max_y_) {
            return;
        }

        const f32 u = (world_x - min_x_) / (max_x_ - min_x_);
        const f32 v = (world_y - min_y_) / (max_y_ - min_y_);

        const i32 raw_gx = floor_to_i32_saturated(u * static_cast<f32>(width_));
        const i32 raw_gy = floor_to_i32_saturated(v * static_cast<f32>(height_));

        const u32 gx = static_cast<u32>(
            std::clamp(raw_gx, 0, static_cast<i32>(width_) - 1));
        const u32 gy = static_cast<u32>(
            std::clamp(raw_gy, 0, static_cast<i32>(height_) - 1));

        cells_[static_cast<usize>(gy) * static_cast<usize>(width_) + static_cast<usize>(gx)] +=
            weight;
    }

    f32 sample(u32 gx, u32 gy) const noexcept {
        if (gx >= width_ || gy >= height_) {
            return 0.0f;
        }
        return cells_[static_cast<usize>(gy) * static_cast<usize>(width_) + static_cast<usize>(gx)];
    }

    f32 max_value() const noexcept {
        f32 peak = 0.0f;
        for (f32 v : cells_) {
            if (v > peak) {
                peak = v;
            }
        }
        return peak;
    }

    void clear() noexcept {
        std::fill(cells_.begin(), cells_.end(), 0.0f);
    }

    void render_rgb24(std::vector<u8>& out_rgb) const {
        if (width_ == 0u || height_ == 0u) {
            out_rgb.clear();
            return;
        }

        const usize cell_count = static_cast<usize>(width_) * static_cast<usize>(height_);
        out_rgb.resize(cell_count * 3u);

        const f32 peak = max_value();
        const f32 inv_peak = (peak > 0.0f) ? (1.0f / peak) : 0.0f;

        for (usize i = 0u; i < cell_count; ++i) {
            const f32 norm = cells_[i] * inv_peak;
            u8 r = 0u;
            u8 g = 0u;
            u8 b = 0u;
            thermal_color_rgb24(norm, r, g, b);
            const usize px = i * 3u;
            out_rgb[px + 0u] = r;
            out_rgb[px + 1u] = g;
            out_rgb[px + 2u] = b;
        }
    }

    bool save_png(const char* path) const {
        if (path == nullptr || path[0] == '\0' || width_ == 0u || height_ == 0u) {
            return false;
        }
        std::vector<u8> rgb;
        render_rgb24(rgb);
        return geai::observer::write_png(path, rgb.data(), width_, height_);
    }

    // Returns the world-space center of the highest-density cell.
    // Returns false (and zeros outputs) if the heatmap is empty or has no recorded density.
    bool hotspot(f32& out_world_x, f32& out_world_y) const noexcept {
        if (width_ == 0u || height_ == 0u) {
            out_world_x = 0.0f;
            out_world_y = 0.0f;
            return false;
        }

        f32 best_val = 0.0f;
        u32 best_gx = 0u;
        u32 best_gy = 0u;

        for (u32 gy = 0u; gy < height_; ++gy) {
            const usize row = static_cast<usize>(gy) * static_cast<usize>(width_);
            for (u32 gx = 0u; gx < width_; ++gx) {
                const f32 val = cells_[row + static_cast<usize>(gx)];
                if (val > best_val) {
                    best_val = val;
                    best_gx = gx;
                    best_gy = gy;
                }
            }
        }

        if (best_val <= 0.0f) {
            out_world_x = 0.0f;
            out_world_y = 0.0f;
            return false;
        }

        const f32 cell_w = (max_x_ - min_x_) / static_cast<f32>(width_);
        const f32 cell_h = (max_y_ - min_y_) / static_cast<f32>(height_);
        out_world_x = min_x_ + (static_cast<f32>(best_gx) + 0.5f) * cell_w;
        out_world_y = min_y_ + (static_cast<f32>(best_gy) + 0.5f) * cell_h;
        return true;
    }

    u32 width() const noexcept { return width_; }
    u32 height() const noexcept { return height_; }
    bool empty() const noexcept { return width_ == 0u || height_ == 0u; }

private:
    u32 width_ = 0u;
    u32 height_ = 0u;
    f32 min_x_ = 0.0f;
    f32 min_y_ = 0.0f;
    f32 max_x_ = 1.0f;
    f32 max_y_ = 1.0f;
    std::vector<f32> cells_;
};

// ============================================================================
// Match & Balance Telemetry
// ============================================================================

struct MatchTelemetry {
    u64 ticks = 0u;
    f64 damage_dealt = 0.0;
    f64 damage_taken = 0.0;
    u32 kills = 0u;
    u32 deaths = 0u;
    u64 stuck_ticks = 0u;
    u32 pickups = 0u;
    i64 gold_earned = 0;
    i64 gold_spent = 0;

    f32 tick_rate_hz = 60.0f;
    f32 stuck_epsilon = 1e-3f;

    void reset() noexcept {
        ticks = 0u;
        damage_dealt = 0.0;
        damage_taken = 0.0;
        kills = 0u;
        deaths = 0u;
        stuck_ticks = 0u;
        pickups = 0u;
        gold_earned = 0;
        gold_spent = 0;
    }

    void record_tick(f32 moved_dist, bool move_input_held) noexcept {
        ++ticks;
        if (move_input_held) {
            const f32 eps = (std::isfinite(stuck_epsilon) && stuck_epsilon >= 0.0f)
                                ? stuck_epsilon
                                : 1e-3f;
            if (!std::isfinite(moved_dist) || moved_dist < eps) {
                ++stuck_ticks;
            }
        }
    }

    void record_damage(f32 dealt, f32 taken) noexcept {
        if (std::isfinite(dealt) && dealt > 0.0f) {
            damage_dealt += static_cast<f64>(dealt);
        }
        if (std::isfinite(taken) && taken > 0.0f) {
            damage_taken += static_cast<f64>(taken);
        }
    }

    void record_kill() noexcept { ++kills; }
    void record_death() noexcept { ++deaths; }
    void record_pickup(u32 count = 1u) noexcept { pickups += count; }

    void record_economy(i32 gold_delta) noexcept {
        if (gold_delta > 0) {
            gold_earned += static_cast<i64>(gold_delta);
        } else if (gold_delta < 0) {
            gold_spent += -static_cast<i64>(gold_delta);
        }
    }

    f64 dps() const noexcept {
        if (ticks == 0u || !std::isfinite(tick_rate_hz) || tick_rate_hz <= 0.0f) {
            return 0.0;
        }
        const f64 seconds = static_cast<f64>(ticks) / static_cast<f64>(tick_rate_hz);
        if (seconds <= 0.0) {
            return 0.0;
        }
        return damage_dealt / seconds;
    }

    f64 kd_ratio() const noexcept {
        if (deaths == 0u) {
            return static_cast<f64>(kills);
        }
        return static_cast<f64>(kills) / static_cast<f64>(deaths);
    }

    f64 stuck_ratio() const noexcept {
        if (ticks == 0u) {
            return 0.0;
        }
        return static_cast<f64>(stuck_ticks) / static_cast<f64>(ticks);
    }

    i64 net_gold_flow() const noexcept { return gold_earned - gold_spent; }

    std::string export_json() const {
        auto append_u64 = [](std::string& out, u64 v) {
            char buf[32]{};
            const auto res = std::to_chars(buf, buf + sizeof(buf), v);
            if (res.ec == std::errc{}) {
                out.append(buf, static_cast<usize>(res.ptr - buf));
            } else {
                out.push_back('0');
            }
        };

        auto append_i64 = [](std::string& out, i64 v) {
            char buf[32]{};
            const auto res = std::to_chars(buf, buf + sizeof(buf), v);
            if (res.ec == std::errc{}) {
                out.append(buf, static_cast<usize>(res.ptr - buf));
            } else {
                out.push_back('0');
            }
        };

        auto append_f64 = [](std::string& out, f64 v) {
            const f64 safe = std::isfinite(v) ? v : 0.0;
            char buf[64]{};
            const auto res = std::to_chars(buf, buf + sizeof(buf), safe, std::chars_format::fixed, 6);
            if (res.ec == std::errc{}) {
                out.append(buf, static_cast<usize>(res.ptr - buf));
            } else {
                out.append("0.000000");
            }
        };

        std::string out;
        out.reserve(384u);
        out.append("{\"ticks\":");
        append_u64(out, ticks);
        out.append(",\"tick_rate_hz\":");
        append_f64(out, static_cast<f64>(tick_rate_hz));
        out.append(",\"damage_dealt\":");
        append_f64(out, damage_dealt);
        out.append(",\"damage_taken\":");
        append_f64(out, damage_taken);
        out.append(",\"dps\":");
        append_f64(out, dps());
        out.append(",\"kills\":");
        append_u64(out, static_cast<u64>(kills));
        out.append(",\"deaths\":");
        append_u64(out, static_cast<u64>(deaths));
        out.append(",\"kd_ratio\":");
        append_f64(out, kd_ratio());
        out.append(",\"stuck_ticks\":");
        append_u64(out, stuck_ticks);
        out.append(",\"stuck_ratio\":");
        append_f64(out, stuck_ratio());
        out.append(",\"pickups\":");
        append_u64(out, static_cast<u64>(pickups));
        out.append(",\"gold_earned\":");
        append_i64(out, gold_earned);
        out.append(",\"gold_spent\":");
        append_i64(out, gold_spent);
        out.append(",\"net_gold_flow\":");
        append_i64(out, net_gold_flow());
        out.push_back('}');
        return out;
    }
};

}  // namespace geai::analytics
