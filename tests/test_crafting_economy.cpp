#include "geai/crafting_economy.hpp"
#include "test_support.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace {

using namespace geai;
using namespace geai::econ;

bool approx_eq(f32 a, f32 b, f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_inventory_stacking_and_caps() {
    Inventory inv;
    inv.init(3, 50.0f);

    CHECK(inv.slot_cap() == 3u);
    CHECK(approx_eq(inv.max_weight(), 50.0f));
    CHECK(inv.used_slots() == 0u);
    CHECK(inv.free_slots() == 3u);

    // Auto-stack across partial slots (max_stack = 5).
    CHECK(inv.add_item("arrow", 7, 5, 0.5f) == 7u);
    CHECK(inv.count_of("arrow") == 7u);
    CHECK(inv.used_slots() == 2u);
    CHECK(approx_eq(inv.total_weight(), 3.5f));

    // Top up existing partial stack (3 more to fill slot 1) + 4 into slot 2.
    CHECK(inv.add_item("arrow", 7, 5, 0.5f) == 7u);
    CHECK(inv.count_of("arrow") == 14u);
    CHECK(inv.used_slots() == 3u);
    CHECK(inv.free_slots() == 0u);
    CHECK(approx_eq(inv.total_weight(), 7.0f));

    // Slot cap enforcement: only 1 more arrow fits in the 3rd slot (5+5+5 = 15).
    CHECK(inv.add_item("arrow", 10, 5, 0.5f) == 1u);
    CHECK(inv.count_of("arrow") == 15u);
    CHECK(inv.add_item("wood", 1, 10, 1.0f) == 0u);

    // Removal frees slots & weight.
    CHECK(inv.remove_item("arrow", 6) == 6u);
    CHECK(inv.count_of("arrow") == 9u);
    CHECK(inv.used_slots() == 2u);
    CHECK(approx_eq(inv.total_weight(), 4.5f));

    // Weight cap enforcement: remaining weight is 45.5f, unit_weight = 10.0f -> fits 4.
    CHECK(inv.add_item("iron_block", 10, 64, 10.0f) == 4u);
    CHECK(inv.count_of("iron_block") == 4u);
    CHECK(approx_eq(inv.total_weight(), 44.5f));
    CHECK(inv.add_item("iron_block", 1, 64, 10.0f) == 0u);

    // Invalid inputs rejected cleanly.
    CHECK(inv.add_item("", 5, 10, 1.0f) == 0u);
    CHECK(inv.add_item("stone", 0, 10, 1.0f) == 0u);
    CHECK(inv.add_item("stone", 5, 0, 1.0f) == 0u);
    CHECK(inv.add_item("stone", 5, 10, -1.0f) == 0u);
    CHECK(inv.add_item("stone", 5, 10, std::numeric_limits<f32>::quiet_NaN()) == 0u);
    CHECK(inv.add_item("stone", 5, 10, std::numeric_limits<f32>::infinity()) == 0u);

    // Fractional exact-fit weight test (10 * 0.1f == 1.0f).
    Inventory pouch;
    pouch.init(2, 1.0f);
    CHECK(pouch.add_item("coin", 10, 20, 0.1f) == 10u);
    CHECK(pouch.count_of("coin") == 10u);
    CHECK(pouch.add_item("coin", 1, 20, 0.1f) == 0u);
}

void test_inventory_transfer() {
    Inventory src;
    Inventory dst;
    src.init(4, 100.0f);
    dst.init(2, 12.0f);

    CHECK(src.add_item("ore", 10, 4, 2.5f) == 10u);
    CHECK(src.count_of("ore") == 10u);

    // Self-transfer is a no-op.
    CHECK(src.transfer_to(src, "ore", 5) == 0u);
    CHECK(src.count_of("ore") == 10u);

    // Destination weight cap is 12.0f -> only 4 ore (10.0f) fit even though 8 requested.
    CHECK(src.transfer_to(dst, "ore", 8) == 4u);
    CHECK(src.count_of("ore") == 6u);
    CHECK(dst.count_of("ore") == 4u);
    CHECK(approx_eq(dst.total_weight(), 10.0f));
    CHECK(approx_eq(src.total_weight(), 15.0f));

    // Transferring more than available transfers only what remains (when dst has room).
    Inventory chest;
    chest.init(10, 500.0f);
    CHECK(src.transfer_to(chest, "ore", 99) == 6u);
    CHECK(src.count_of("ore") == 0u);
    CHECK(chest.count_of("ore") == 6u);
}

void test_crafting_json_and_atomic_craft() {
    const char* kRecipesJson = R"JSON({
        "recipes": [
            {
                "id": "smelt_iron",
                "station": "furnace",
                "inputs": [
                    { "item_id": "iron_ore", "count": 2 },
                    { "item_id": "coal", "count": 1 }
                ],
                "outputs": [
                    { "item_id": "iron_ingot", "count": 1, "max_stack": 16, "unit_weight": 2.0 }
                ]
            },
            {
                "id": "iron_sword",
                "station": "anvil",
                "inputs": [
                    { "item_id": "iron_ingot", "count": 2 },
                    { "item_id": "wood_stick", "count": 1 }
                ],
                "outputs": [
                    { "item_id": "iron_sword", "count": 1, "max_stack": 1, "unit_weight": 6.0 }
                ]
            },
            {
                "id": "torch",
                "inputs": [
                    { "item_id": "wood_stick", "count": 1 },
                    { "item_id": "coal", "count": 1 }
                ],
                "outputs": [
                    { "item_id": "torch", "count": 4, "max_stack": 32, "unit_weight": 0.25 }
                ]
            }
        ]
    })JSON";

    CraftingBook book;
    std::string err;
    CHECK(parse_recipes_json(kRecipesJson, book, err));
    CHECK(err.empty());
    CHECK(book.recipes().size() == 3u);

    // Invalid JSON and duplicate ID rejection (atomic: book unchanged).
    CHECK(!parse_recipes_json("{bad json", book, err));
    CHECK(!err.empty());
    CHECK(book.recipes().size() == 3u);

    const char* kDupJson = R"JSON([
        {
            "id": "smelt_iron",
            "inputs": [{ "item_id": "iron_ore", "count": 1 }],
            "outputs": [{ "item_id": "iron_ingot", "count": 1 }]
        }
    ])JSON";
    CHECK(!parse_recipes_json(kDupJson, book, err));
    CHECK(!err.empty());
    CHECK(book.recipes().size() == 3u);

    // Setup inventory for smelting & station mismatch checks.
    Inventory inv;
    inv.init(4, 20.0f);
    CHECK(inv.add_item("iron_ore", 4, 16, 1.5f) == 4u);
    CHECK(inv.add_item("coal", 2, 16, 0.5f) == 2u);
    CHECK(inv.add_item("wood_stick", 2, 16, 0.5f) == 2u);

    // Station mismatch rejected.
    CHECK(!book.can_craft("smelt_iron", inv, ""));
    CHECK(!book.can_craft("smelt_iron", inv, "anvil"));
    CHECK(!book.craft("smelt_iron", inv, "anvil"));
    CHECK(inv.count_of("iron_ore") == 4u);
    CHECK(inv.count_of("coal") == 2u);

    // Valid station succeeds twice.
    CHECK(book.can_craft("smelt_iron", inv, "furnace"));
    CHECK(book.craft("smelt_iron", inv, "furnace"));
    CHECK(book.craft("smelt_iron", inv, "furnace"));
    CHECK(inv.count_of("iron_ore") == 0u);
    CHECK(inv.count_of("coal") == 0u);
    CHECK(inv.count_of("iron_ingot") == 2u);

    // Atomic craft rejection on insufficient output weight capacity:
    // Currently inventory has 2 iron_ingot (4.0) + 2 wood_stick (1.0) = 5.0 weight.
    // Make a tight inventory where sword (6.0) exceeds max_weight even after removing inputs.
    Inventory tight;
    tight.init(2, 5.5f);
    CHECK(tight.add_item("iron_ingot", 2, 16, 2.0f) == 2u);
    CHECK(tight.add_item("wood_stick", 1, 16, 0.5f) == 1u);
    CHECK(!book.can_craft("iron_sword", tight, "anvil"));
    CHECK(!book.craft("iron_sword", tight, "anvil"));
    // Inputs must remain untouched!
    CHECK(tight.count_of("iron_ingot") == 2u);
    CHECK(tight.count_of("wood_stick") == 1u);
    CHECK(tight.count_of("iron_sword") == 0u);

    // Succeeds when removing inputs frees a slot needed by the output:
    Inventory exact_slots;
    exact_slots.init(2, 10.0f);
    CHECK(exact_slots.add_item("iron_ingot", 2, 16, 2.0f) == 2u);
    CHECK(exact_slots.add_item("wood_stick", 1, 16, 0.5f) == 1u);
    CHECK(exact_slots.free_slots() == 0u);
    CHECK(book.can_craft("iron_sword", exact_slots, "anvil"));
    CHECK(book.craft("iron_sword", exact_slots, "anvil"));
    CHECK(exact_slots.count_of("iron_ingot") == 0u);
    CHECK(exact_slots.count_of("wood_stick") == 0u);
    CHECK(exact_slots.count_of("iron_sword") == 1u);

    // Hand-craftable recipe (empty station) works anywhere.
    Inventory hand;
    hand.init(3, 10.0f);
    CHECK(hand.add_item("wood_stick", 1, 16, 0.5f) == 1u);
    CHECK(hand.add_item("coal", 1, 16, 0.5f) == 1u);
    CHECK(book.craft("torch", hand, ""));
    CHECK(hand.count_of("torch") == 4u);
}

void test_skill_tree_dag_and_unlocking() {
    SkillTree tree;
    CHECK(tree.add_node(SkillNode{"basic_mining", 1, {}, false}));
    CHECK(tree.add_node(SkillNode{"smelting", 2, {"basic_mining"}, false}));
    CHECK(tree.add_node(SkillNode{"forging", 2, {"basic_mining"}, false}));
    CHECK(tree.add_node(SkillNode{"master_smith", 4, {"smelting", "forging"}, false}));
    // Duplicate id rejected.
    CHECK(!tree.add_node(SkillNode{"forging", 1, {}, false}));

    std::string err;
    CHECK(tree.validate_acyclic(err));
    CHECK(err.empty());

    u32 points = 6;
    // Cannot unlock child before prereq.
    CHECK(!tree.can_unlock("smelting", points));
    CHECK(!tree.unlock("smelting", points));
    CHECK(points == 6u);

    // Unlock root.
    CHECK(tree.can_unlock("basic_mining", points));
    CHECK(tree.unlock("basic_mining", points));
    CHECK(points == 5u);
    CHECK(tree.is_unlocked("basic_mining"));
    // Cannot unlock twice.
    CHECK(!tree.can_unlock("basic_mining", points));
    CHECK(!tree.unlock("basic_mining", points));

    // Unlock both branches.
    CHECK(tree.unlock("smelting", points));
    CHECK(points == 3u);
    CHECK(!tree.can_unlock("master_smith", points));  // forging still locked & insufficient points
    CHECK(tree.unlock("forging", points));
    CHECK(points == 1u);

    // Prereqs met, but insufficient points (cost = 4, points = 1).
    CHECK(!tree.can_unlock("master_smith", points));
    CHECK(!tree.unlock("master_smith", points));
    CHECK(points == 1u);

    // Grant points and unlock capstone.
    points += 3;
    CHECK(tree.can_unlock("master_smith", points));
    CHECK(tree.unlock("master_smith", points));
    CHECK(points == 0u);
    CHECK(tree.unlocked_count() == 4u);

    // Cycle detection: 3-node cycle A -> B -> C -> A.
    SkillTree cyclic;
    CHECK(cyclic.add_node(SkillNode{"A", 1, {"C"}, false}));
    CHECK(cyclic.add_node(SkillNode{"B", 1, {"A"}, false}));
    CHECK(cyclic.add_node(SkillNode{"C", 1, {"B"}, false}));
    CHECK(!cyclic.validate_acyclic(err));
    CHECK(!err.empty());

    // Self-loop detection: X -> X.
    SkillTree self_loop;
    CHECK(self_loop.add_node(SkillNode{"X", 1, {"X"}, false}));
    CHECK(!self_loop.validate_acyclic(err));
    CHECK(!err.empty());

    // Missing prerequisite detection.
    SkillTree broken;
    CHECK(broken.add_node(SkillNode{"advanced", 2, {"nonexistent"}, false}));
    CHECK(!broken.validate_acyclic(err));
    CHECK(!err.empty());
}

}  // namespace

int main() {
    test_inventory_stacking_and_caps();
    test_inventory_transfer();
    test_crafting_json_and_atomic_craft();
    test_skill_tree_dag_and_unlocking();
    return ::test::finish("test_crafting_economy");
}
