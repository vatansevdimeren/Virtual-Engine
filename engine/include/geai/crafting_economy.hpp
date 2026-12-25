#pragma once

#include "geai/json.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::econ {

// ============================================================================
// Slot-Based Inventory
// ============================================================================

struct ItemSlot {
    std::string item_id;
    u32 count = 0;
    u32 max_stack = 1;
    f32 unit_weight = 0.0f;

    bool is_empty() const noexcept { return count == 0 || item_id.empty(); }
};

class Inventory {
public:
    Inventory() = default;

    void init(usize slot_cap, f32 max_weight) {
        slots_.assign(slot_cap, ItemSlot{});
        if (std::isnan(max_weight) || max_weight < 0.0f) {
            max_weight_ = 0.0f;
        } else {
            max_weight_ = max_weight;
        }
    }

    void clear() noexcept {
        for (ItemSlot& slot : slots_) {
            slot.item_id.clear();
            slot.count = 0;
            slot.max_stack = 1;
            slot.unit_weight = 0.0f;
        }
    }

    usize slot_cap() const noexcept { return slots_.size(); }
    f32 max_weight() const noexcept { return max_weight_; }
    const std::vector<ItemSlot>& slots() const noexcept { return slots_; }

    usize used_slots() const noexcept {
        usize used = 0;
        for (const ItemSlot& slot : slots_) {
            if (!slot.is_empty()) {
                ++used;
            }
        }
        return used;
    }

    usize free_slots() const noexcept { return slots_.size() - used_slots(); }

    f32 total_weight() const noexcept { return static_cast<f32>(total_weight_f64()); }

    f32 remaining_weight() const noexcept {
        const f64 rem = static_cast<f64>(max_weight_) - total_weight_f64();
        return rem > 0.0 ? static_cast<f32>(rem) : 0.0f;
    }

    u32 count_of(std::string_view id) const noexcept {
        if (id.empty()) {
            return 0;
        }
        u64 total = 0;
        for (const ItemSlot& slot : slots_) {
            if (!slot.is_empty() && slot.item_id == id) {
                total += static_cast<u64>(slot.count);
            }
        }
        constexpr u64 kMaxU32 = static_cast<u64>((std::numeric_limits<u32>::max)());
        return total > kMaxU32 ? (std::numeric_limits<u32>::max)() : static_cast<u32>(total);
    }

    // Adds up to `count` items, auto-stacking into existing partial slots first and then into
    // empty slots, while strictly enforcing both slot_cap and max_weight.
    // Returns the number of items actually added.
    u32 add_item(std::string_view id, u32 count, u32 max_stack = 64, f32 unit_weight = 0.0f) {
        if (id.empty() || count == 0 || max_stack == 0) {
            return 0;
        }
        if (!std::isfinite(unit_weight) || unit_weight < 0.0f) {
            return 0;
        }

        u32 remaining = count;
        if (unit_weight > 0.0f) {
            const f64 max_w = static_cast<f64>(max_weight_);
            const f64 cur_w = total_weight_f64();
            const f64 eps = (max_w > 1.0 ? max_w : 1.0) * 1e-6;
            const f64 rem_w = max_w - cur_w;
            if (rem_w + eps < static_cast<f64>(unit_weight)) {
                return 0;
            }
            const f64 fit = std::floor((rem_w + eps) / static_cast<f64>(unit_weight));
            if (fit <= 0.0) {
                return 0;
            }
            if (fit < static_cast<f64>(remaining)) {
                remaining = static_cast<u32>(fit);
            }
        }

        const u32 target_to_add = remaining;

        // Pass 1: top up existing partial stacks of the same item.
        for (ItemSlot& slot : slots_) {
            if (remaining == 0) {
                break;
            }
            if (!slot.is_empty() && slot.item_id == id && slot.count < slot.max_stack) {
                const u32 space = slot.max_stack - slot.count;
                const u32 add_now = remaining < space ? remaining : space;
                slot.count += add_now;
                remaining -= add_now;
            }
        }

        // Pass 2: allocate into empty slots.
        for (ItemSlot& slot : slots_) {
            if (remaining == 0) {
                break;
            }
            if (slot.is_empty()) {
                const u32 add_now = remaining < max_stack ? remaining : max_stack;
                slot.item_id.assign(id.data(), id.size());
                slot.count = add_now;
                slot.max_stack = max_stack;
                slot.unit_weight = unit_weight;
                remaining -= add_now;
            }
        }

        return target_to_add - remaining;
    }

    // Removes up to `count` items matching `id` (consuming from trailing slots first).
    // Returns the number of items actually removed.
    u32 remove_item(std::string_view id, u32 count) noexcept {
        if (id.empty() || count == 0) {
            return 0;
        }
        u32 remaining = count;
        for (usize i = slots_.size(); i > 0 && remaining > 0; --i) {
            ItemSlot& slot = slots_[i - 1];
            if (!slot.is_empty() && slot.item_id == id) {
                const u32 take = remaining < slot.count ? remaining : slot.count;
                slot.count -= take;
                remaining -= take;
                if (slot.count == 0) {
                    slot.item_id.clear();
                    slot.max_stack = 1;
                    slot.unit_weight = 0.0f;
                }
            }
        }
        return count - remaining;
    }

    // Atomically transfers up to `count` units of `id` from this inventory to `dst`.
    // Respects source availability as well as destination slot & weight limits.
    // Returns the number of items actually transferred.
    u32 transfer_to(Inventory& dst, std::string_view id, u32 count) {
        if (this == &dst || id.empty() || count == 0) {
            return 0;
        }

        u32 available = 0;
        u32 src_max_stack = 1;
        f32 src_unit_weight = 0.0f;
        bool found = false;

        for (const ItemSlot& slot : slots_) {
            if (!slot.is_empty() && slot.item_id == id) {
                if (!found) {
                    src_max_stack = slot.max_stack;
                    src_unit_weight = slot.unit_weight;
                    found = true;
                }
                const u32 cap = (std::numeric_limits<u32>::max)() - available;
                available += (slot.count < cap ? slot.count : cap);
            }
        }

        if (!found || available == 0) {
            return 0;
        }

        const u32 to_move = count < available ? count : available;
        const u32 moved = dst.add_item(id, to_move, src_max_stack, src_unit_weight);
        if (moved > 0) {
            (void)remove_item(id, moved);
        }
        return moved;
    }

private:
    f64 total_weight_f64() const noexcept {
        f64 sum = 0.0;
        for (const ItemSlot& slot : slots_) {
            if (!slot.is_empty()) {
                sum += static_cast<f64>(slot.count) * static_cast<f64>(slot.unit_weight);
            }
        }
        return sum;
    }

    std::vector<ItemSlot> slots_;
    f32 max_weight_ = 0.0f;
};

// ============================================================================
// Crafting Engine (Recipe Book)
// ============================================================================

struct Ingredient {
    std::string item_id;
    u32 count = 0;
    u32 max_stack = 64;
    f32 unit_weight = 0.0f;
};

struct Recipe {
    std::string id;
    std::string station;
    std::vector<Ingredient> inputs;
    std::vector<Ingredient> outputs;
};

class CraftingBook {
public:
    CraftingBook() = default;

    void clear() noexcept { recipes_.clear(); }

    const std::vector<Recipe>& recipes() const noexcept { return recipes_; }

    const Recipe* find_recipe(std::string_view recipe_id) const noexcept {
        for (const Recipe& recipe : recipes_) {
            if (recipe.id == recipe_id) {
                return &recipe;
            }
        }
        return nullptr;
    }

    bool add_recipe(Recipe recipe) {
        if (recipe.id.empty() || find_recipe(recipe.id) != nullptr) {
            return false;
        }
        for (const Ingredient& in : recipe.inputs) {
            if (in.item_id.empty() || in.count == 0) {
                return false;
            }
        }
        for (const Ingredient& out : recipe.outputs) {
            if (out.item_id.empty() || out.count == 0 || out.max_stack == 0 ||
                !std::isfinite(out.unit_weight) || out.unit_weight < 0.0f) {
                return false;
            }
        }
        recipes_.push_back(std::move(recipe));
        return true;
    }

    bool can_craft(std::string_view recipe_id, const Inventory& inv, std::string_view station = "") const {
        const Recipe* recipe = find_recipe(recipe_id);
        if (recipe == nullptr) {
            return false;
        }
        if (!recipe->station.empty() && recipe->station != station) {
            return false;
        }

        Inventory sim = inv;
        return apply_recipe_unchecked(*recipe, sim);
    }

    // Atomic craft: verifies station, all inputs, and output capacity (slots & weight) on a
    // shadow copy before committing to `inv`. On failure, `inv` is completely unchanged.
    bool craft(std::string_view recipe_id, Inventory& inv, std::string_view station = "") const {
        const Recipe* recipe = find_recipe(recipe_id);
        if (recipe == nullptr) {
            return false;
        }
        if (!recipe->station.empty() && recipe->station != station) {
            return false;
        }

        Inventory sim = inv;
        if (!apply_recipe_unchecked(*recipe, sim)) {
            return false;
        }
        inv = std::move(sim);
        return true;
    }

private:
    static bool apply_recipe_unchecked(const Recipe& recipe, Inventory& sim) {
        for (const Ingredient& in : recipe.inputs) {
            if (sim.count_of(in.item_id) < in.count) {
                return false;
            }
            if (sim.remove_item(in.item_id, in.count) != in.count) {
                return false;
            }
        }
        for (const Ingredient& out : recipe.outputs) {
            if (sim.add_item(out.item_id, out.count, out.max_stack, out.unit_weight) != out.count) {
                return false;
            }
        }
        return true;
    }

    std::vector<Recipe> recipes_;
};

namespace detail {

inline bool parse_positive_u32(const json::Value& v, u32& out) noexcept {
    if (!v.is_number()) {
        return false;
    }
    const f64 n = v.as_number();
    if (!std::isfinite(n) || n < 1.0 || n > static_cast<f64>((std::numeric_limits<u32>::max)())) {
        return false;
    }
    if (std::floor(n) != n) {
        return false;
    }
    out = static_cast<u32>(n);
    return true;
}

inline bool parse_ingredient_array(
    const json::Value& arr,
    std::string_view field_name,
    std::string_view recipe_id,
    std::vector<Ingredient>& out_list,
    std::string& err) {
    if (!arr.is_array()) {
        err = "Recipe '" + std::string(recipe_id) + "' field '" + std::string(field_name) + "' must be an array";
        return false;
    }
    out_list.clear();
    out_list.reserve(arr.size());

    for (usize i = 0; i < arr.size(); ++i) {
        const json::Value& entry = arr[i];
        if (!entry.is_object()) {
            err = "Recipe '" + std::string(recipe_id) + "' " + std::string(field_name) + " element must be an object";
            return false;
        }
        const json::Value* id_val = entry.find("item_id");
        if (id_val == nullptr || !id_val->is_string() || id_val->as_string().empty()) {
            err = "Recipe '" + std::string(recipe_id) + "' " + std::string(field_name) +
                  " element missing non-empty string 'item_id'";
            return false;
        }
        const json::Value* count_val = entry.find("count");
        u32 count = 0;
        if (count_val == nullptr || !parse_positive_u32(*count_val, count)) {
            err = "Recipe '" + std::string(recipe_id) + "' " + std::string(field_name) +
                  " element has invalid positive integer 'count'";
            return false;
        }

        Ingredient ing;
        ing.item_id = id_val->as_string();
        ing.count = count;

        if (const json::Value* stack_val = entry.find("max_stack"); stack_val != nullptr) {
            u32 max_stack = 0;
            if (!parse_positive_u32(*stack_val, max_stack)) {
                err = "Recipe '" + std::string(recipe_id) + "' " + std::string(field_name) +
                      " element has invalid positive integer 'max_stack'";
                return false;
            }
            ing.max_stack = max_stack;
        }

        if (const json::Value* weight_val = entry.find("unit_weight"); weight_val != nullptr) {
            if (!weight_val->is_number()) {
                err = "Recipe '" + std::string(recipe_id) + "' " + std::string(field_name) +
                      " element 'unit_weight' must be a number";
                return false;
            }
            const f64 w = weight_val->as_number();
            if (!std::isfinite(w) || w < 0.0 || w > static_cast<f64>((std::numeric_limits<f32>::max)())) {
                err = "Recipe '" + std::string(recipe_id) + "' " + std::string(field_name) +
                      " element 'unit_weight' must be finite and non-negative";
                return false;
            }
            ing.unit_weight = static_cast<f32>(w);
        }

        out_list.push_back(std::move(ing));
    }
    return true;
}

}  // namespace detail

// Parses a JSON document (either `{"recipes": [...]}` or a top-level `[...]`) into `book`.
// Atomic: on failure, `book` is not modified and `err` describes the problem.
inline bool parse_recipes_json(std::string_view text, CraftingBook& book, std::string& err) {
    err.clear();
    json::Value root;
    json::ParseError parse_err;
    if (!json::parse(text, root, parse_err)) {
        err = "JSON parse error at line " + std::to_string(parse_err.line) + ", col " +
              std::to_string(parse_err.column) + ": " + parse_err.message;
        return false;
    }

    const json::Value* list = nullptr;
    if (root.is_array()) {
        list = &root;
    } else if (root.is_object()) {
        list = root.find("recipes");
        if (list == nullptr || !list->is_array()) {
            err = "Root object must contain a 'recipes' array";
            return false;
        }
    } else {
        err = "Root JSON value must be an array or an object with a 'recipes' array";
        return false;
    }

    std::vector<Recipe> parsed;
    parsed.reserve(list->size());

    for (usize i = 0; i < list->size(); ++i) {
        const json::Value& obj = (*list)[i];
        if (!obj.is_object()) {
            err = "Recipe entry at index " + std::to_string(i) + " must be an object";
            return false;
        }

        const json::Value* id_val = obj.find("id");
        if (id_val == nullptr || !id_val->is_string() || id_val->as_string().empty()) {
            err = "Recipe entry at index " + std::to_string(i) + " missing non-empty string 'id'";
            return false;
        }

        Recipe recipe;
        recipe.id = id_val->as_string();

        if (book.find_recipe(recipe.id) != nullptr) {
            err = "Duplicate recipe id '" + recipe.id + "'";
            return false;
        }
        for (const Recipe& existing : parsed) {
            if (existing.id == recipe.id) {
                err = "Duplicate recipe id '" + recipe.id + "'";
                return false;
            }
        }

        if (const json::Value* station_val = obj.find("station"); station_val != nullptr) {
            if (!station_val->is_string()) {
                err = "Recipe '" + recipe.id + "' field 'station' must be a string";
                return false;
            }
            recipe.station = station_val->as_string();
        }

        const json::Value* inputs_val = obj.find("inputs");
        if (inputs_val == nullptr) {
            err = "Recipe '" + recipe.id + "' missing 'inputs' array";
            return false;
        }
        if (!detail::parse_ingredient_array(*inputs_val, "inputs", recipe.id, recipe.inputs, err)) {
            return false;
        }

        const json::Value* outputs_val = obj.find("outputs");
        if (outputs_val == nullptr) {
            err = "Recipe '" + recipe.id + "' missing 'outputs' array";
            return false;
        }
        if (!detail::parse_ingredient_array(*outputs_val, "outputs", recipe.id, recipe.outputs, err)) {
            return false;
        }

        parsed.push_back(std::move(recipe));
    }

    for (Recipe& recipe : parsed) {
        if (!book.add_recipe(std::move(recipe))) {
            err = "Failed to register parsed recipe";
            return false;
        }
    }
    return true;
}

// ============================================================================
// DAG Skill / Tech Tree
// ============================================================================

struct SkillNode {
    std::string id;
    u32 cost = 0;
    std::vector<std::string> prereqs;
    bool unlocked = false;
};

class SkillTree {
public:
    SkillTree() = default;

    void clear() noexcept { nodes_.clear(); }

    const std::vector<SkillNode>& nodes() const noexcept { return nodes_; }

    const SkillNode* find_node(std::string_view id) const noexcept {
        for (const SkillNode& node : nodes_) {
            if (node.id == id) {
                return &node;
            }
        }
        return nullptr;
    }

    SkillNode* find_node(std::string_view id) noexcept {
        for (SkillNode& node : nodes_) {
            if (node.id == id) {
                return &node;
            }
        }
        return nullptr;
    }

    bool add_node(SkillNode node) {
        if (node.id.empty() || find_node(node.id) != nullptr) {
            return false;
        }
        nodes_.push_back(std::move(node));
        return true;
    }

    bool is_unlocked(std::string_view id) const noexcept {
        const SkillNode* node = find_node(id);
        return node != nullptr && node->unlocked;
    }

    usize unlocked_count() const noexcept {
        usize count = 0;
        for (const SkillNode& node : nodes_) {
            if (node.unlocked) {
                ++count;
            }
        }
        return count;
    }

    // Validates that all prerequisites reference existing nodes and that the dependency graph
    // contains no cycles (using deterministic iterative 3-color DFS).
    bool validate_acyclic(std::string& err) const {
        err.clear();
        const usize n = nodes_.size();

        // Build deterministic index adjacency list (node -> prereq indices).
        std::vector<std::vector<usize>> deps(n);
        for (usize i = 0; i < n; ++i) {
            deps[i].reserve(nodes_[i].prereqs.size());
            for (const std::string& prereq_id : nodes_[i].prereqs) {
                const usize dep_idx = index_of(prereq_id);
                if (dep_idx == n) {
                    err = "Skill '" + nodes_[i].id + "' references missing prerequisite '" + prereq_id + "'";
                    return false;
                }
                deps[i].push_back(dep_idx);
            }
        }

        // 0 = unvisited (white), 1 = active on stack (gray), 2 = finished (black)
        std::vector<u8> color(n, 0);
        struct Frame {
            usize node_idx = 0;
            usize next_edge = 0;
        };
        std::vector<Frame> stack;
        stack.reserve(n);

        for (usize start = 0; start < n; ++start) {
            if (color[start] != 0) {
                continue;
            }
            color[start] = 1;
            stack.push_back(Frame{start, 0});

            while (!stack.empty()) {
                Frame& top = stack.back();
                if (top.next_edge < deps[top.node_idx].size()) {
                    const usize next = deps[top.node_idx][top.next_edge];
                    ++top.next_edge;
                    if (color[next] == 1) {
                        err = "Cycle detected in skill tree involving '" + nodes_[next].id + "'";
                        return false;
                    }
                    if (color[next] == 0) {
                        color[next] = 1;
                        stack.push_back(Frame{next, 0});
                    }
                } else {
                    color[top.node_idx] = 2;
                    stack.pop_back();
                }
            }
        }

        return true;
    }

    bool can_unlock(std::string_view id, u32 available_points) const noexcept {
        const SkillNode* node = find_node(id);
        if (node == nullptr || node->unlocked || available_points < node->cost) {
            return false;
        }
        for (const std::string& prereq_id : node->prereqs) {
            const SkillNode* prereq = find_node(prereq_id);
            if (prereq == nullptr || !prereq->unlocked) {
                return false;
            }
        }
        return true;
    }

    bool unlock(std::string_view id, u32& available_points) noexcept {
        if (!can_unlock(id, available_points)) {
            return false;
        }
        SkillNode* node = find_node(id);
        available_points -= node->cost;
        node->unlocked = true;
        return true;
    }

private:
    usize index_of(std::string_view id) const noexcept {
        for (usize i = 0; i < nodes_.size(); ++i) {
            if (nodes_[i].id == id) {
                return i;
            }
        }
        return nodes_.size();
    }

    std::vector<SkillNode> nodes_;
};

}  // namespace geai::econ
