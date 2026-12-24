#pragma once

#include "geai/ecs.hpp"
#include "geai/physics.hpp"
#include "geai/types.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace geai::observer {

// ============================================================================
// Anomaly Detector Types & Configuration
// ============================================================================

enum AnomalyType : u8 {
    ANOMALY_NONE = 0,
    ANOMALY_NAN_POSITION = 1,
    ANOMALY_INF_POSITION = 2,
    ANOMALY_NAN_VELOCITY = 3,
    ANOMALY_INF_VELOCITY = 4,
    ANOMALY_OUT_OF_BOUNDS = 5,
    ANOMALY_STUCK = 6,
};

const char* anomaly_type_name(AnomalyType type) noexcept;
const char* entity_tag_name(u32 tag) noexcept;

struct AnomalyRecord {
    EntityId entity = EntityId::invalid();
    AnomalyType type = ANOMALY_NONE;
    f32 pos_x = 0.0f;
    f32 pos_y = 0.0f;
    f32 vel_x = 0.0f;
    f32 vel_y = 0.0f;
    u32 stuck_ticks = 0;
    u64 tick = 0;
};

struct AnomalyConfig {
    // An entity is stuck if it stays within this distance of one point for stuck_tick_threshold
    // ticks although it is a player or its speed is at least stuck_min_speed.
    f32 stuck_displacement_epsilon = 1e-3f;
    f32 stuck_min_speed = 0.05f;
    u32 stuck_tick_threshold = 60u;
    u32 max_records = 256u;
    bool check_nan_inf = true;
    bool check_bounds = true;
    bool check_stuck = true;
};

// Records are grouped by severity (NaN/Inf, then out-of-bounds, then stuck) so that a cap on their
// number drops the least severe first. The counters always cover all anomalies.
struct AnomalyReport {
    u64 tick = 0;
    u32 nan_inf_count = 0;
    u32 out_of_bounds_count = 0;
    u32 stuck_count = 0;
    std::vector<AnomalyRecord> records;

    void clear() noexcept {
        tick = 0;
        nan_inf_count = 0;
        out_of_bounds_count = 0;
        stuck_count = 0;
        records.clear();
    }

    bool has_anomalies() const noexcept {
        return nan_inf_count != 0u || out_of_bounds_count != 0u || stuck_count != 0u || !records.empty();
    }
};

class AnomalyDetector {
public:
    AnomalyDetector() = default;

    void reset() noexcept;

    // Allocates everything update() needs for worlds of this size, so that it never touches the
    // heap in the simulation loop. Copy-assigning into the detector keeps the reservation.
    void reserve(u32 max_entities, u32 max_records);

    // Inspects world state and updates internal stuck-tracking history. The history is dropped if
    // the tick went backwards; call reset() when switching to another or a re-initialized world.
    const AnomalyReport& update(const ecs::World& world, const AnomalyConfig& config = {});

    // Stateless inspection (checks NaN/Inf and out-of-bounds without mutating stuck history).
    static AnomalyReport analyze_stateless(const ecs::World& world,
                                           const AnomalyConfig& config = {});

    const AnomalyReport& last_report() const noexcept { return last_report_; }

private:
    struct TrackedEntity {
        u32 generation = 0;
        f32 anchor_x = 0.0f;
        f32 anchor_y = 0.0f;
        u32 stuck_ticks = 0;
        u8 initialized = 0;
    };

    std::vector<TrackedEntity> tracked_;
    u64 last_tick_ = 0;
    AnomalyReport last_report_{};
};

// ============================================================================
// Semantic Scene Graph Exporter (Compact Low-Token JSON)
// ============================================================================

struct ObserverConfig {
    u32 max_entities_in_json = 256u;
    u32 max_collisions_in_json = 64u;
    u32 max_anomalies_in_json = 64u;
    f32 proximity_threshold = 4.0f;  // Max gap between collider AABBs for player_near_* relations
};

class SemanticObserver {
public:
    static std::string export_json(const ecs::World& world,
                                   const physics::CollisionEventBuffer* collisions = nullptr,
                                   const AnomalyReport* anomalies = nullptr,
                                   const ObserverConfig& config = {});

    // Writes null-terminated JSON into out_buffer.
    // Returns true on success (setting *out_written to strlen(json) if non-null).
    // Returns false if buffer is too small (setting *out_written to required bytes including '\0').
    static bool export_json_to_buffer(const ecs::World& world,
                                      char* out_buffer,
                                      usize buffer_size,
                                      usize* out_written,
                                      const physics::CollisionEventBuffer* collisions = nullptr,
                                      const AnomalyReport* anomalies = nullptr,
                                      const ObserverConfig& config = {});
};

// ============================================================================
// Headless CPU Software Renderer (RGB24 Framebuffer + Binary PPM P6)
// ============================================================================

struct Color {
    u8 r = 0;
    u8 g = 0;
    u8 b = 0;
};

struct RenderConfig {
    u32 width = 320u;
    u32 height = 240u;
    AABB viewport{{-20.0f, -15.0f}, {20.0f, 15.0f}};
    bool draw_velocities = true;
    bool draw_collisions = true;
    bool draw_grid = true;
    f32 grid_spacing = 5.0f;
    f32 velocity_scale = 0.25f;
    Color background{18, 22, 30};
    Color grid_color{38, 46, 62};
};

class SoftwareRenderer {
public:
    // render() rejects larger frames instead of attempting multi-gigabyte allocations.
    static constexpr u32 kMaxDimension = 65535u;
    static constexpr u64 kMaxPixels = 1ULL << 28u;

    SoftwareRenderer() = default;

    bool render(const ecs::World& world,
                const RenderConfig& config,
                const physics::CollisionEventBuffer* collisions = nullptr);

    // file_path is UTF-8.
    bool write_ppm(const char* file_path) const;

    u32 width() const noexcept { return width_; }
    u32 height() const noexcept { return height_; }
    const u8* data() const noexcept { return framebuffer_.data(); }
    usize byte_size() const noexcept { return framebuffer_.size(); }

    static Color tag_color(u32 tag) noexcept;

    // ------------------------------------------------------------------------
    // Pixel canvas used by the game view. Origin is the top-left pixel, all corners are inclusive,
    // and everything outside the frame is clipped. Only begin_frame() may allocate, and only when
    // the frame grows.
    // ------------------------------------------------------------------------
    bool begin_frame(u32 width, u32 height, Color background);

    void set_pixel(i32 x, i32 y, Color color) noexcept;
    void fill_rect(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept;
    void draw_rect_outline(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept;
    void draw_line(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept;

    // Shapes inscribed in the given box; the triangle points up.
    void fill_ellipse(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept;
    void fill_triangle(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept;
    void fill_diamond(i32 x0, i32 y0, i32 x1, i32 y1, Color color) noexcept;

    // Multiplies the frame's brightness by keep / 256 inside the box (for overlays).
    void darken_rect(i32 x0, i32 y0, i32 x1, i32 y1, u32 keep) noexcept;

    // Mixes color into the frame: alpha 0 = nothing, 256 = only color.
    void blend_rect(i32 x0, i32 y0, i32 x1, i32 y1, Color color, u32 alpha) noexcept;

    // Built-in 6x11 bitmap font: ASCII plus the Turkish letters. Text is UTF-8; characters without
    // a glyph are drawn as a box. (x, y) is the top-left corner; there is no line wrapping.
    static constexpr i32 kGlyphAdvance = 6;
    static constexpr i32 kGlyphHeight = 11;
    void draw_text(i32 x, i32 y, i32 scale, std::string_view utf8, Color color) noexcept;
    static i32 text_width(std::string_view utf8, i32 scale) noexcept;

private:
    void clear(Color color) noexcept;
    void draw_cross(i32 cx, i32 cy, i32 radius, Color color) noexcept;

    u32 width_ = 0;
    u32 height_ = 0;
    std::vector<u8> framebuffer_;
};

}  // namespace geai::observer
