#pragma once

#include "geai/game_view.hpp"
#include "geai/json.hpp"
#include "geai/window.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace geai::studio {

// ============================================================================
// LevelEditor: changes the levels of a blueprint by hand, with the mouse
//
// Works on the JSON document, not on the running game. Every change is compiled at once and refused
// if the result is not a valid game, so document() can always be played.
// ============================================================================

class LevelEditor {
public:
    // What the user holds down now. The pointer is in canvas pixels.
    struct Input {
        f32 x = 0.0f;
        f32 y = 0.0f;
        bool left = false;
        u32 buttons = 0u;            // game::Button mask; the directions move the picture
    };

    // One thing of the level: an entry of "entities" or a cell of "tiles".
    struct Item {
        bool is_tile = false;
        u32 prefab = 0u;
        usize index = 0u;            // Of the entry, or the row
        usize part = 0u;             // Of a "repeat", or the column
        AABB box{};
    };

    // Returns false if the document is not a valid game.
    bool open(const json::Value& document, u32 level);
    void close();
    bool is_open() const noexcept { return open_; }

    void handle(const platform::WindowEvent& event);
    void update(const Input& input, u32 width, u32 height);
    bool draw(observer::SoftwareRenderer& canvas, u32 width, u32 height) const;

    const json::Value& document() const noexcept { return document_; }
    bool is_changed() const noexcept { return !undo_.empty(); }
    u32 level() const noexcept { return level_; }
    const std::vector<Item>& items() const noexcept { return items_; }
    const game::Camera& camera() const noexcept { return camera_; }
    // The kind of thing that a click puts down.
    u32 chosen() const noexcept { return chosen_; }
    void choose(u32 prefab) noexcept;
    const std::string& notice() const noexcept { return notice_; }

private:
    struct Version {
        json::Value document;
        u32 level = 0u;
    };

    bool take(json::Value next, u32 level, bool same_step);
    void undo();
    void collect_items();
    const Item* item_at(Vec2 world) const noexcept;
    Vec2 snapped(Vec2 center, Vec2 half) const noexcept;
    // Where a thing ends up that is let go at center: in the middle of a cell of the map or on the grid.
    Vec2 target(const Item& item, Vec2 center) const noexcept;
    Vec2 cell_center(u32 prefab, usize row, usize column) const noexcept;
    bool find_place(u32 prefab, Vec2 center, Vec2 half, usize& row, usize& column) const noexcept;
    bool find_cell(Vec2 world, usize& row, usize& column) const noexcept;
    bool fits_tiles(u32 prefab) const noexcept;
    bool put(json::Value& document, u32 prefab, Vec2 center, Vec2 half, json::Value entry) const;
    static json::Value take_out(json::Value& document, u32 level, const Item& item);
    // Center and half size of what a click puts down now. Returns whether it goes by the cells of the map.
    bool landing(Vec2& center, Vec2& half) const noexcept;
    void place(bool same_step);
    void remove();
    void move(const Item& item, Vec2 center);
    void resize(f32 dx, f32 dy);
    void add_level();
    void show_level(u32 level);
    void say(std::string text);

    static constexpr usize kMaxUndo = 200u;

    json::Value document_;
    game::GameRuntime game_;         // Only to look at: the level as it starts
    std::vector<Version> undo_;
    std::vector<Item> items_;
    game::Camera camera_{};
    Input input_{};
    Vec2 pointer_{};                 // In the world
    Vec2 grab_{};                    // From the center of the dragged thing to the pointer
    Item dragged_{};
    f64 grid_ = 0.5;
    f32 zoom_ = 1.0f;
    u32 level_ = 0u;
    u32 chosen_ = 0u;
    u32 notice_frames_ = 0u;
    bool open_ = false;
    bool dragging_ = false;
    bool painting_ = false;          // Tiles are being put down while the button is held
    bool has_camera_ = false;
    std::string notice_;
};

}  // namespace geai::studio
