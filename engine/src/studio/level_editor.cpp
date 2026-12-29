#include "geai/level_editor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>

namespace geai::studio {

namespace {

using game::Prefab;
using observer::Color;
using observer::SoftwareRenderer;
using platform::Key;

constexpr Color kWhite{255, 255, 255};
constexpr Color kGray{185, 190, 205};
constexpr Color kAccent{120, 200, 255};
constexpr Color kWarn{255, 214, 120};
constexpr f32 kPanSpeed = 7.0f;  // Pixels per frame

// Three decimals are enough for a level and keep the file readable.
f64 rounded(f64 v) noexcept {
    return std::round(v * 1000.0) / 1000.0;
}

json::Value pair(f64 x, f64 y) {
    json::Value v = json::Value::make_array();
    v.push_back(json::Value::make_number(rounded(x)));
    v.push_back(json::Value::make_number(rounded(y)));
    return v;
}

Vec2 pair_at(const json::Value& object, std::string_view key, Vec2 fallback) noexcept {
    const json::Value* v = object.find(key);
    if (v == nullptr || !v->is_array() || v->size() != 2u) {
        return fallback;
    }
    return {static_cast<f32>((*v)[0].as_number()), static_cast<f32>((*v)[1].as_number())};
}

json::Value* level_of(json::Value& document, u32 level) noexcept {
    json::Value* levels = document.find("levels");
    return levels != nullptr && level < levels->size() ? &(*levels)[level] : nullptr;
}

const json::Value* level_of(const json::Value& document, u32 level) noexcept {
    const json::Value* levels = document.find("levels");
    return levels != nullptr && level < levels->size() ? &(*levels)[level] : nullptr;
}

struct TileMap {
    const json::Value* rows = nullptr;
    const json::Value* legend = nullptr;
    Vec2 origin{};
    f32 cell = 1.0f;
    usize width = 0u;
    explicit operator bool() const noexcept { return rows != nullptr && legend != nullptr; }
};

TileMap tile_map(const json::Value& document, u32 level, Vec2 corner) noexcept {
    TileMap map{};
    const json::Value* data = level_of(document, level);
    const json::Value* tiles = data != nullptr ? data->find("tiles") : nullptr;
    if (tiles == nullptr) {
        return map;
    }
    map.rows = tiles->find("rows");
    map.legend = tiles->find("legend");
    map.origin = pair_at(*tiles, "origin", corner);
    const json::Value* cell = tiles->find("cell");
    map.cell = cell != nullptr ? static_cast<f32>(cell->as_number(1.0)) : 1.0f;
    for (usize r = 0; map.rows != nullptr && r < map.rows->size(); ++r) {
        map.width = std::max(map.width, (*map.rows)[r].as_string().size());
    }
    return map;
}

std::string without_end(std::string_view text, usize most) {
    if (text.size() <= most) {
        return std::string(text);
    }
    while (most > 0u && (static_cast<u8>(text[most]) & 0xC0u) == 0x80u) {
        --most;
    }
    return std::string(text.substr(0, most)) + "...";
}

// The compiler writes for the AI, in English. These are the mistakes that a hand can make.
std::string explain(const game::Diagnostics& diagnostics) {
    for (const game::Diagnostic& d : diagnostics.items) {
        if (d.severity != game::Severity::Error) {
            continue;
        }
        if (d.code == "no_player") {
            return "Cannot do that: level must keep a player";
        }
        if (d.code == "outside_bounds") {
            return "Cannot do that: outside level bounds";
        }
        if (d.code == "spawn_blocked") {
            return "Cannot do that: player would spawn inside a wall";
        }
        if (d.code == "too_many") {
            return "Cannot do that: too many entities";
        }
        return "Cannot do that: game would not be valid";
    }
    return "Cannot do that";
}

}  // namespace

// ============================================================================
// The document
// ============================================================================

bool LevelEditor::open(const json::Value& document, u32 level) {
    close();
    if (!take(document, level, true)) {
        return false;
    }
    undo_.clear();
    open_ = true;
    // The button that is held now belongs to the game.
    input_.left = true;
    chosen_ = 0u;
    for (const Item& item : items_) {  // Begin with something that is there, but not the player
        if (game_.blueprint().prefabs[item.prefab].controller.type == game::ControllerType::None) {
            chosen_ = item.prefab;
            break;
        }
    }
    return true;
}

void LevelEditor::close() {
    open_ = false;
    dragging_ = false;
    painting_ = false;
    has_camera_ = false;
    zoom_ = 1.0f;
    notice_.clear();
    notice_frames_ = 0u;
    undo_.clear();
    items_.clear();
    document_ = json::Value{};
}

// Makes next the document if it is a valid game. same_step: undone together with the change before.
bool LevelEditor::take(json::Value next, u32 level, bool same_step) {
    game::Diagnostics diagnostics;
    game::Blueprint blueprint;
    if (!game::compile_blueprint(next, blueprint, diagnostics)) {
        say(explain(diagnostics));
        return false;
    }
    game::GameRuntime fresh;
    if (!fresh.init(blueprint)) {
        say("Cannot do that: out of memory");
        return false;
    }
    level = std::min(level, static_cast<u32>(blueprint.levels.size() - 1u));
    fresh.load_level(level);
    if (!same_step) {
        undo_.push_back(Version{std::move(document_), level_});
        if (undo_.size() > kMaxUndo) {
            // The first version stays: it says whether anything has changed.
            undo_.erase(undo_.begin() + 1);
        }
    }
    game_ = std::move(fresh);
    document_ = std::move(next);
    level_ = level;
    chosen_ = std::min(chosen_, static_cast<u32>(game_.blueprint().prefabs.size() - 1u));
    collect_items();
    return true;
}

void LevelEditor::undo() {
    if (undo_.empty()) {
        say("Nothing to undo");
        return;
    }
    Version before = std::move(undo_.back());
    undo_.pop_back();
    if (take(std::move(before.document), before.level, true)) {
        say("Undone");
    }
}

void LevelEditor::collect_items() {
    items_.clear();
    const game::Blueprint& bp = game_.blueprint();
    const auto prefab_named = [&](std::string_view name) {
        u32 i = 0u;
        while (i < bp.prefabs.size() && bp.prefabs[i].name != name) {
            ++i;
        }
        return i;
    };
    const TileMap map = tile_map(document_, level_, bp.levels[level_].bounds.min);
    if (map) {
        u32 legend[256];
        std::fill(std::begin(legend), std::end(legend), game::kNone);
        for (usize i = 0; i < map.legend->size(); ++i) {
            const std::string& key = map.legend->keys()[i];
            if (key.size() == 1u) {
                legend[static_cast<u8>(key[0])] = prefab_named((*map.legend)[i].as_string());
            }
        }
        const usize height = map.rows->size();
        for (usize r = 0; r < height; ++r) {
            const std::string& row = (*map.rows)[r].as_string();
            for (usize c = 0; c < row.size(); ++c) {
                const u32 prefab = row[c] == '.' || row[c] == ' ' ? game::kNone : legend[static_cast<u8>(row[c])];
                if (prefab >= bp.prefabs.size()) {
                    continue;
                }
                items_.push_back(Item{true, prefab, r, c,
                                      AABB::from_center_half_extents(cell_center(prefab, r, c), bp.prefabs[prefab].half)});
            }
        }
    }
    const json::Value* level = level_of(document_, level_);
    const json::Value* entities = level != nullptr ? level->find("entities") : nullptr;
    for (usize i = 0; entities != nullptr && i < entities->size(); ++i) {
        const json::Value& entry = (*entities)[i];
        const u32 prefab = prefab_named(entry.string_at("prefab"));
        if (prefab >= bp.prefabs.size()) {
            continue;
        }
        const Vec2 half = pair_at(entry, "size", bp.prefabs[prefab].half * 2.0f) * 0.5f;
        const Vec2 at = pair_at(entry, "at", {});
        usize count = 1u;
        Vec2 step{};
        if (const json::Value* repeat = entry.find("repeat")) {
            const json::Value* n = repeat->find("count");
            count = n != nullptr ? static_cast<usize>(std::clamp(n->as_number(1.0), 1.0, 200.0)) : 1u;
            step = pair_at(*repeat, "step", {});
        }
        for (usize k = 0; k < count; ++k) {
            items_.push_back(Item{false, prefab, i, k,
                                  AABB::from_center_half_extents(at + step * static_cast<f32>(k), half)});
        }
    }
}

// The smallest thing at this place: a coin in front of a wall is meant, not the wall.
const LevelEditor::Item* LevelEditor::item_at(Vec2 world) const noexcept {
    const Item* best = nullptr;
    f32 smallest = 0.0f;
    for (const Item& item : items_) {
        const Vec2 size = item.box.size();
        // Very small things are easier to hit than they look.
        const Vec2 slack{std::max(0.0f, 0.25f - size.x * 0.5f), std::max(0.0f, 0.25f - size.y * 0.5f)};
        const f32 area = size.x * size.y;
        if (AABB{item.box.min - slack, item.box.max + slack}.contains(world) && (best == nullptr || area <= smallest)) {
            best = &item;
            smallest = area;
        }
    }
    return best;
}

// Puts the lower left corner on the grid, so that things of any size stand next to each other.
Vec2 LevelEditor::snapped(Vec2 center, Vec2 half) const noexcept {
    const auto one = [&](f32 at, f32 reach) {
        const f64 low = static_cast<f64>(at) - static_cast<f64>(reach);
        return static_cast<f32>(rounded(std::round(low / grid_) * grid_ + static_cast<f64>(reach)));
    };
    return {one(center.x, half.x), one(center.y, half.y)};
}

bool LevelEditor::find_cell(Vec2 world, usize& row, usize& column) const noexcept {
    const TileMap map = tile_map(document_, level_, game_.blueprint().levels[level_].bounds.min);
    if (!map) {
        return false;
    }
    const f32 x = std::floor((world.x - map.origin.x) / map.cell);
    const f32 y = std::floor((world.y - map.origin.y) / map.cell);
    if (x < 0.0f || y < 0.0f || x >= static_cast<f32>(map.width) || y >= static_cast<f32>(map.rows->size())) {
        return false;
    }
    column = static_cast<usize>(x);
    row = map.rows->size() - 1u - static_cast<usize>(y);
    return true;
}

// Sizes and places are calculated back from boxes, which rounds them.
static bool same(Vec2 a, Vec2 b) noexcept { return std::fabs(a.x - b.x) < 1e-3f && std::fabs(a.y - b.y) < 1e-3f; }

// A sign with its own text or a door that leads somewhere cannot be a character of the map.
static bool has_own_members(const json::Value& entry) noexcept {
    return entry.find("text") != nullptr || entry.find("id") != nullptr || entry.find("to") != nullptr;
}

// Is this kind of thing part of the map of this level, or could it be?
bool LevelEditor::fits_tiles(u32 prefab) const noexcept {
    const Prefab& p = game_.blueprint().prefabs[prefab];
    const TileMap map = tile_map(document_, level_, game_.blueprint().levels[level_].bounds.min);
    if (!map) {
        return false;
    }
    for (usize i = 0; i < map.legend->size(); ++i) {
        if ((*map.legend)[i].as_string() == p.name) {
            return true;
        }
    }
    return p.half.x == map.cell * 0.5f && p.half.y == map.cell * 0.5f;
}

Vec2 LevelEditor::cell_center(u32 prefab, usize row, usize column) const noexcept {
    const game::Blueprint& bp = game_.blueprint();
    const TileMap map = tile_map(document_, level_, bp.levels[level_].bounds.min);
    if (!map) {
        return {};
    }
    Vec2 center = map.origin + Vec2{(static_cast<f32>(column) + 0.5f) * map.cell,
                                    (static_cast<f32>(map.rows->size() - row) - 0.5f) * map.cell};
    // In side view things stand on the floor of their cell.
    center.y += bp.side_view ? bp.prefabs[prefab].half.y - map.cell * 0.5f : 0.0f;
    return center;
}

// The cell for a thing with this center, if it belongs into the map.
bool LevelEditor::find_place(u32 prefab, Vec2 center, Vec2 half, usize& row, usize& column) const noexcept {
    const Vec2 usual = game_.blueprint().prefabs[prefab].half;
    if (!same(half, usual) || !fits_tiles(prefab)) {
        return false;
    }
    const Vec2 lift = cell_center(prefab, 0u, 0u);
    usize r = 0u;
    usize c = 0u;
    // The same distance from the middle of its cell as the thing in the first cell.
    const TileMap map = tile_map(document_, level_, game_.blueprint().levels[level_].bounds.min);
    const f32 middle = map.origin.y + (static_cast<f32>(map.rows->size()) - 0.5f) * map.cell;
    if (!find_cell({center.x, center.y - (lift.y - middle)}, r, c)) {
        return false;
    }
    row = r;
    column = c;
    return true;
}

// Where a thing lands that is dropped here.
Vec2 LevelEditor::target(const Item& item, Vec2 center) const noexcept {
    usize row = 0u;
    usize column = 0u;
    const Vec2 half = item.box.half_extents();
    const json::Value* levels = document_.find("levels");
    const json::Value* entities = !item.is_tile && levels != nullptr && level_ < levels->size() ? (*levels)[level_].find("entities") : nullptr;
    const bool own = entities != nullptr && item.index < entities->size() && has_own_members((*entities)[item.index]);
    return !own && find_place(item.prefab, center, half, row, column) ? cell_center(item.prefab, row, column) : snapped(center, half);
}

// Adds a thing to the level: into the map if it belongs there and the cell is free, otherwise as an
// entry of "entities", for which the old one is the pattern if it has been there before. Returns false if the map has no character left for it.
bool LevelEditor::put(json::Value& document, u32 prefab, Vec2 center, Vec2 half, json::Value entry) const {
    const Prefab& p = game_.blueprint().prefabs[prefab];
    json::Value* level = level_of(document, level_);
    if (level == nullptr) {
        return false;
    }
    usize row = 0u;
    usize column = 0u;
    if (!has_own_members(entry) && find_place(prefab, center, half, row, column)) {
        json::Value& tiles = *level->find("tiles");
        json::Value& legend = *tiles.find("legend");
        std::string text = (*tiles.find("rows"))[row].as_string();
        char code = '\0';
        for (usize i = 0; i < legend.size() && code == '\0'; ++i) {
            code = legend[i].as_string() == p.name ? legend.keys()[i][0] : '\0';
        }
        if (code == '\0') {
            for (const char c : std::string_view("#abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")) {
                if (legend.find(std::string_view(&c, 1u)) == nullptr) {
                    code = c;
                    legend.set(std::string(1u, c), json::Value::make_string(p.name));
                    break;
                }
            }
        }
        if (code != '\0') {
            text.resize(std::max(text.size(), column + 1u), '.');
            if (text[column] == '.' || text[column] == ' ') {
                text[column] = code;
                (*tiles.find("rows"))[row] = json::Value::make_string(std::move(text));
                return true;
            }
            return false;
        }
    }
    entry.set("prefab", json::Value::make_string(p.name));
    entry.set("at", pair(static_cast<f64>(center.x), static_cast<f64>(center.y)));
    if (!same(half, p.half)) {
        entry.set("size", pair(static_cast<f64>(half.x) * 2.0, static_cast<f64>(half.y) * 2.0));
    } else {
        (void)entry.erase("size");
    }
    if (level->find("entities") == nullptr) {
        level->set("entities", json::Value::make_array());
    }
    level->find("entities")->push_back(std::move(entry));
    return true;
}

// Returns its entry, or an empty object for a character of the map.
json::Value LevelEditor::take_out(json::Value& document, u32 level, const Item& item) {
    json::Value* data = level_of(document, level);
    if (data == nullptr) {
        return json::Value::make_object();
    }
    if (item.is_tile) {
        json::Value& row = (*data->find("tiles")->find("rows"))[item.index];
        std::string text = row.as_string();
        text[item.part] = '.';
        row = json::Value::make_string(std::move(text));
        return json::Value::make_object();
    }
    json::Value& entities = *data->find("entities");
    json::Value entry = entities[item.index];
    entities.erase_index(item.index);
    const json::Value* repeat = entry.find("repeat");
    if (repeat == nullptr) {
        return entry;
    }
    // One of a row was meant: the others become entries of their own.
    const Vec2 at = pair_at(entry, "at", {});
    const Vec2 step = pair_at(*repeat, "step", {});
    const json::Value* n = repeat->find("count");
    const usize count = n != nullptr ? static_cast<usize>(std::clamp(n->as_number(1.0), 1.0, 200.0)) : 1u;
    usize place = item.index;
    for (usize k = 0; k < count; ++k) {
        if (k == item.part) {
            continue;
        }
        json::Value one = entry;
        one.erase("repeat");
        const f64 nth = static_cast<f64>(k);
        one.set("at", pair(static_cast<f64>(at.x) + nth * static_cast<f64>(step.x),
                           static_cast<f64>(at.y) + nth * static_cast<f64>(step.y)));
        entities.insert(place++, std::move(one));
    }
    (void)entry.erase("repeat");
    return entry;
}

// ============================================================================
// Changes
// ============================================================================

bool LevelEditor::landing(Vec2& center, Vec2& half) const noexcept {
    const game::Blueprint& bp = game_.blueprint();
    const Prefab& p = bp.prefabs[chosen_];
    half = p.half;
    if (p.controller.type != game::ControllerType::None) {  // A player moves here with the size it has in this level
        const auto it = std::find_if(items_.begin(), items_.end(), [&](const Item& item) { return item.prefab == chosen_; });
        half = it != items_.end() && !same(it->box.half_extents(), half) ? it->box.half_extents() : half;
    }
    usize row = 0u;
    usize column = 0u;
    if (fits_tiles(chosen_) && find_cell(pointer_, row, column)) {
        center = cell_center(chosen_, row, column);
        center.y += bp.side_view ? half.y - p.half.y : 0.0f;
        return true;
    }
    center = snapped(pointer_, half);
    return false;
}

void LevelEditor::place(bool same_step) {
    // take() replaces the blueprint: nothing may point into it after that.
    const bool is_player = game_.blueprint().prefabs[chosen_].controller.type != game::ControllerType::None;
    Vec2 center{};
    Vec2 half{};
    const bool in_map = landing(center, half);
    // A small thing does not cover its cell, and a click lasts several frames: never two at one place.
    for (const Item& item : items_) {
        if (item.prefab == chosen_ && same(item.box.center(), center)) {
            if (!same_step) {
                say("Already placed here");
            }
            return;
        }
    }
    json::Value next = document_;
    json::Value entry = json::Value::make_object();
    if (is_player) {
        // There is one of each player: it moves here.
        for (const Item& item : items_) {
            if (item.prefab == chosen_) {
                entry = take_out(next, level_, item);
                break;
            }
        }
    }
    if (put(next, chosen_, center, half, std::move(entry))) {
        painting_ = take(std::move(next), level_, same_step) && in_map && !is_player;
    }
}

void LevelEditor::remove() {
    const Item* item = item_at(pointer_);
    if (item == nullptr) {
        say("Hover over an item to delete it");
        return;
    }
    json::Value next = document_;
    const json::Value entry = take_out(next, level_, *item);  // take() replaces the items
    bool unlinked = false;
    const std::string id(entry.string_at("id"));
    json::Value* entities = id.empty() ? nullptr : level_of(next, level_)->find("entities");
    for (usize i = 0; entities != nullptr && i < entities->size(); ++i) {
        if ((*entities)[i].string_at("to") == id) {
            unlinked = (*entities)[i].erase("to") || unlinked;
        }
    }
    if (take(std::move(next), level_, false) && unlinked) {
        say("Deleted; doors leading to it are now unlinked");
    }
}

void LevelEditor::move(const Item& item, Vec2 center) {
    json::Value next = document_;
    json::Value entry = take_out(next, level_, item);
    if (put(next, item.prefab, center, item.box.half_extents(), std::move(entry))) {
        (void)take(std::move(next), level_, false);
    }
}

void LevelEditor::resize(f32 dx, f32 dy) {
    const Item* item = item_at(pointer_);
    if (item == nullptr) {
        say("Hover over an item to resize it");
        return;
    }
    if (game_.blueprint().prefabs[item->prefab].controller.type != game::ControllerType::None) {
        say("Player size cannot be changed here");
        return;
    }
    const f32 step = static_cast<f32>(grid_);
    const Vec2 size{item->box.size().x + dx * step, item->box.size().y + dy * step};
    if (size.x < 0.1f || size.y < 0.1f) {
        say("Cannot make it smaller");
        return;
    }
    // The lower left corner stays where it is.
    const Vec2 half = size * 0.5f;
    json::Value next = document_;
    const Item old = *item;
    json::Value entry = take_out(next, level_, old);
    if (put(next, old.prefab, old.box.min + half, half, std::move(entry))) {
        (void)take(std::move(next), level_, false);
    }
}

void LevelEditor::add_level() {
    if (game_.blueprint().levels.size() >= game::kMaxLevels) {
        say("Cannot do that: a game can have at most " + std::to_string(game::kMaxLevels) + " levels");
        return;
    }
    json::Value next = document_;
    json::Value& levels = *next.find("levels");
    json::Value copy = levels[level_];
    const u32 number = static_cast<u32>(levels.size());
    copy.set("name", json::Value::make_string("Level " + std::to_string(number + 1u)));
    levels.push_back(std::move(copy));
    // Rules for certain levels hold in the copy too, and what won the game in the last level leads on.
    json::Value* rules = next.find("rules");
    for (usize r = 0; rules != nullptr && r < rules->size(); ++r) {
        json::Value* only = (*rules)[r].find("levels");
        bool in_original = only == nullptr;
        bool only_in_last = number == 1u;
        for (usize i = 0; only != nullptr && i < only->size(); ++i) {
            in_original = in_original || (*only)[i].as_number() == static_cast<f64>(level_ + 1u);
            only_in_last = only_in_last || (only->size() == 1u && (*only)[i].as_number() == static_cast<f64>(number));
        }
        if (only != nullptr && in_original) {
            only->push_back(json::Value::make_number(static_cast<f64>(number + 1u)));
        }
        for (const char* list : {"do", "else"}) {
            json::Value* actions = only_in_last ? (*rules)[r].find(list) : nullptr;
            for (usize i = 0; actions != nullptr && i < actions->size(); ++i) {
                if ((*actions)[i].string_at("action") == "win") {
                    (*actions)[i].set("action", json::Value::make_string("next_level"));
                }
            }
        }
    }
    json::Value* hud = next.find("hud");
    for (usize h = 0; hud != nullptr && h < hud->size(); ++h) {
        json::Value* only = (*hud)[h].find("levels");
        bool in_original = false;
        for (usize i = 0; only != nullptr && i < only->size(); ++i) {
            in_original = in_original || (*only)[i].as_number() == static_cast<f64>(level_ + 1u);
        }
        if (in_original) {
            only->push_back(json::Value::make_number(static_cast<f64>(number + 1u)));
        }
    }
    if (take(std::move(next), number, false)) {
        has_camera_ = false;
        say("Appended a copy of this level");
    }
}

void LevelEditor::show_level(u32 level) {
    if (level >= game_.blueprint().levels.size()) {
        say("No more levels (N: add level)");
        return;
    }
    level_ = level;
    game_.load_level(level);
    has_camera_ = false;
    collect_items();
}

void LevelEditor::choose(u32 prefab) noexcept {
    const u32 count = static_cast<u32>(game_.blueprint().prefabs.size());
    chosen_ = count > 0u ? prefab % count : 0u;
}

void LevelEditor::say(std::string text) {
    notice_ = std::move(text);
    notice_frames_ = 240u;
}

// ============================================================================
// Input and picture
// ============================================================================

void LevelEditor::handle(const platform::WindowEvent& event) {
    if (!open_) {
        return;
    }
    if (event.key == Key::FocusLost) {
        dragging_ = false;
        painting_ = false;
        return;
    }
    const u32 count = static_cast<u32>(game_.blueprint().prefabs.size());
    switch (event.key) {
        case Key::WheelUp: choose(chosen_ + count - 1u); return;
        case Key::WheelDown: choose(chosen_ + 1u); return;
        case Key::None: break;
        default:
            if (event.repeat || dragging_ || painting_) {
                return;
            }
            switch (event.key) {
                case Key::RightClick:
                case Key::Delete: remove(); return;
                case Key::F9: undo(); return;
                case Key::F7:
                    if (level_ == 0u) {
                        say("Already at level 1");
                        return;
                    }
                    show_level(level_ - 1u);
                    return;
                case Key::F8: show_level(level_ + 1u); return;
                default: return;
            }
    }
    switch (event.codepoint) {
        case 'q':
        case 'Q': choose(chosen_ + count - 1u); return;
        case 'e':
        case 'E': choose(chosen_ + 1u); return;
        case '+': zoom_ = std::min(zoom_ * 1.25f, 4.0f); return;
        case '-': zoom_ = std::max(zoom_ / 1.25f, 0.2f); return;
        default: break;
    }
    if (event.repeat || dragging_ || painting_) {
        return;
    }
    switch (event.codepoint) {
        case '1': resize(-1.0f, 0.0f); return;
        case '2': resize(1.0f, 0.0f); return;
        case '3': resize(0.0f, -1.0f); return;
        case '4': resize(0.0f, 1.0f); return;
        case 'g':
        case 'G':
            grid_ = grid_ == 0.5 ? 0.1 : (grid_ == 0.1 ? 1.0 : 0.5);
            say(grid_ == 0.5 ? "Grid: 0.5" : (grid_ == 0.1 ? "Grid: 0.1" : "Grid: 1"));
            return;
        case 'n':
        case 'N': add_level(); return;
        default: return;
    }
}

void LevelEditor::update(const Input& input, u32 width, u32 height) {
    if (!open_ || width == 0u || height == 0u) {
        return;
    }
    notice_frames_ -= notice_frames_ > 0u ? 1u : 0u;
    const AABB bounds = game_.blueprint().levels[level_].bounds;
    if (!has_camera_) {
        camera_ = game::compute_camera(game_, width, height);
        has_camera_ = true;
    }
    const Vec2 view = game_.blueprint().view_size;
    camera_.width = width;
    camera_.height = height;
    camera_.scale = std::max(std::min(static_cast<f32>(width) / view.x, static_cast<f32>(height) / view.y) * zoom_, 0.5f);
    const auto held = [&](u32 button) { return (input.buttons & button) != 0u ? kPanSpeed / camera_.scale : 0.0f; };
    camera_.center.x += held(game::BUTTON_RIGHT) - held(game::BUTTON_LEFT);
    camera_.center.y += held(game::BUTTON_UP) - held(game::BUTTON_DOWN);
    camera_.center = {std::clamp(camera_.center.x, bounds.min.x, bounds.max.x),
                      std::clamp(camera_.center.y, bounds.min.y, bounds.max.y)};
    pointer_ = camera_.to_world(input.x, input.y);

    const Input prev_input = input_;
    const bool pressed = input.left && !input_.left;
    const bool released = !input.left && input_.left;
    input_ = input;
    if (pressed) {
        if (const Item* item = item_at(pointer_)) {
            dragged_ = *item;
            grab_ = pointer_ - item->box.center();
            dragging_ = true;
            chosen_ = item->prefab;
        } else {
            place(false);
        }
    } else if (painting_ && input.left && item_at(pointer_) == nullptr) {
        usize row = 0u;
        usize column = 0u;
        if (find_cell(pointer_, row, column)) {
            usize prev_row = 0u;
            usize prev_col = 0u;
            const Vec2 prev_world = camera_.to_world(prev_input.x, prev_input.y);
            if (!find_cell(prev_world, prev_row, prev_col) || prev_row != row || prev_col != column) {
                place(true);
                painting_ = true;  // Also after a cell where it was not possible
            }
        }
    }
    if (released) {
        if (dragging_) {
            const Vec2 to = target(dragged_, pointer_ - grab_);
            const Vec2 way = to - dragged_.box.center();
            // A click that only selects moves nothing.
            const Vec2 moved = pointer_ - grab_ - dragged_.box.center();
            if (moved.length_sq() * camera_.scale * camera_.scale > 16.0f && way.length_sq() > 1e-6f) {
                move(dragged_, to);
            }
        }
        dragging_ = false;
        painting_ = false;
    }
}

bool LevelEditor::draw(SoftwareRenderer& canvas, u32 width, u32 height) const {
    if (!open_ || !has_camera_) {
        return false;
    }
    if (!game::draw_level(canvas, game_, camera_)) {
        return false;
    }
    const game::Blueprint& bp = game_.blueprint();
    const i32 w = static_cast<i32>(width);
    const i32 h = static_cast<i32>(height);
    const auto outline = [&](const AABB& box, Color color) {
        const Vec2 a = camera_.to_screen({box.min.x, box.max.y});
        const Vec2 b = camera_.to_screen({box.max.x, box.min.y});
        // Far outside the picture only the edge matters.
        const auto pixel = [](f32 v) { return static_cast<i32>(std::clamp(v, -8.0f, 8000.0f)); };
        canvas.draw_rect_outline(pixel(a.x), pixel(a.y), std::max(pixel(b.x) - 1, pixel(a.x)),
                                 std::max(pixel(b.y) - 1, pixel(a.y)), color);
    };
    outline(bp.levels[level_].bounds, kGray);
    for (const Item& item : items_) {
        if (!bp.prefabs[item.prefab].visible) {
            outline(item.box, {150, 110, 190});  // Only visible here
        }
    }
    if (dragging_) {
        const Vec2 half = dragged_.box.half_extents();
        outline(dragged_.box, kGray);
        outline(AABB::from_center_half_extents(target(dragged_, pointer_ - grab_), half), kWarn);
    } else if (const Item* item = item_at(pointer_)) {
        outline(item->box, kWarn);
    } else {
        const Prefab& p = bp.prefabs[chosen_];
        Vec2 center{};
        Vec2 half{};
        (void)landing(center, half);
        outline(AABB::from_center_half_extents(center, half), p.color);
    }

    constexpr i32 kLine = SoftwareRenderer::kGlyphHeight + 2;
    canvas.darken_rect(0, 0, w - 1, 2 * kLine + 3, 60u);
    canvas.draw_text(6, 3, 1, "LMB: place/drag   RMB: delete   Wheel, Q/E: prefab   1-4: resize", kWhite);
    canvas.draw_text(6, 3 + kLine, 1, "Arrows: pan   +/-: zoom   G: grid   F7/F8, N: level   F9: undo   F4: done", kGray);

    canvas.darken_rect(0, h - kLine - 5, w - 1, h - 1, 60u);
    const Prefab& p = bp.prefabs[chosen_];
    canvas.fill_rect(6, h - kLine - 1, 14, h - 6, p.color);
    canvas.draw_rect_outline(6, h - kLine - 1, 14, h - 6, kWhite);
    char where[96];
    const int n = std::snprintf(where, sizeof(where), "level %u/%zu   %.1f, %.1f", level_ + 1u, bp.levels.size(),
                                static_cast<double>(pointer_.x), static_cast<double>(pointer_.y));
    const std::string_view place(where, static_cast<usize>(std::clamp(n, 0, static_cast<int>(sizeof(where)) - 1)));
    canvas.draw_text(w - 6 - SoftwareRenderer::text_width(place, 1), h - kLine - 1, 1, place, kGray);
    if (notice_frames_ > 0u) {
        canvas.draw_text(20, h - kLine - 1, 1, without_end(notice_, 76u), kWarn);
    } else {
        canvas.draw_text(20, h - kLine - 1, 1,
                         without_end(p.name, 40u) + "  (" + std::to_string(chosen_ + 1u) + "/" +
                             std::to_string(bp.prefabs.size()) + ")", kAccent);
    }
    return true;
}

}  // namespace geai::studio
