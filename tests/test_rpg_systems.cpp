#include "test_support.hpp"

#include "geai/rpg_systems.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace geai;
using namespace geai::rpg;

namespace {

bool approx_eq(f32 a, f32 b, f32 eps = 1e-4f) noexcept {
    return std::fabs(a - b) <= eps;
}

void test_dialogue_json_and_branching() {
    constexpr const char* kDialogueJson = R"json({
        "nodes": [
            {
                "id": "gate_guard",
                "speaker": "Guard",
                "text": "Halt! Who goes there?",
                "choices": [
                    {
                        "text": "I am a friend. Let me pass.",
                        "next_node": "guard_refuse",
                        "set_flag": "asked_nicely"
                    },
                    {
                        "text": "Show the Royal Seal.",
                        "next_node": "gate_open",
                        "req_flag": "has_royal_seal",
                        "set_flag": "entered_citadel"
                    }
                ]
            },
            {
                "id": "guard_refuse",
                "speaker": "Guard",
                "text": "No seal, no entry. Move along.",
                "choices": [
                    {
                        "text": "Leave.",
                        "next_node": ""
                    }
                ]
            },
            {
                "id": "gate_open",
                "speaker": "Guard",
                "text": "Forgive me! Opening the gate at once.",
                "choices": [
                    {
                        "text": "Proceed inside.",
                        "next_node": ""
                    }
                ]
            }
        ]
    })json";

    DialogueTree tree;
    std::string err;
    CHECK(parse_dialogue_json(kDialogueJson, tree, err));
    CHECK(err.empty());
    CHECK(tree.size() == 3u);
    CHECK(tree.find_node("gate_guard") != nullptr);
    CHECK(tree.find_node("gate_guard")->speaker == "Guard");

    // Branch 1: without "has_royal_seal", only 1 choice is available.
    FlagSet flags;
    DialogueSession session(&tree);
    CHECK(!session.is_active());
    CHECK(!session.start("nonexistent"));
    CHECK(session.start("gate_guard"));
    CHECK(session.is_active());
    CHECK(session.current_node_id() == "gate_guard");

    auto avail = session.available_choices(flags);
    CHECK(avail.size() == 1u);
    CHECK(avail[0]->next_node == "guard_refuse");

    CHECK(!session.choose(5u, flags));  // Out-of-range choice fails cleanly.
    CHECK(session.choose(0u, flags));
    CHECK(flags.find("asked_nicely") != flags.end());
    CHECK(session.current_node_id() == "guard_refuse");

    // Ending dialogue via empty next_node.
    CHECK(session.choose(0u, flags));
    CHECK(!session.is_active());
    CHECK(session.current_node() == nullptr);

    // Branch 2: with "has_royal_seal", gated choice unlocks.
    flags.insert("has_royal_seal");
    CHECK(session.start("gate_guard"));
    avail = session.available_choices(flags);
    CHECK(avail.size() == 2u);
    CHECK(avail[1]->req_flag == "has_royal_seal");

    CHECK(session.choose(1u, flags));
    CHECK(flags.find("entered_citadel") != flags.end());
    CHECK(session.current_node_id() == "gate_open");
    CHECK(session.choose(0u, flags));
    CHECK(!session.is_active());

    // Error handling: invalid JSON and duplicate node id must not corrupt existing tree.
    std::string bad_err;
    CHECK(!parse_dialogue_json("{not valid json", tree, bad_err));
    CHECK(!bad_err.empty());
    CHECK(tree.size() == 3u);

    constexpr const char* kDuplicateJson = R"json({
        "nodes": [
            { "id": "dup", "text": "First" },
            { "id": "dup", "text": "Second" }
        ]
    })json";
    CHECK(!parse_dialogue_json(kDuplicateJson, tree, bad_err));
    CHECK(!bad_err.empty());
    CHECK(tree.size() == 3u);
}

void test_quest_log() {
    QuestLog log;

    CHECK(log.state_of("unknown") == QuestState::NotStarted);

    // Register + start workflow.
    Quest q1;
    q1.id = "slay_slimes";
    q1.title = "Slime Cleanup";
    q1.objectives.push_back(Objective{"kill_slimes", 0u, 3u});
    q1.objectives.push_back(Objective{"collect_gel", 0u, 2u});
    CHECK(log.register_quest(q1));
    CHECK(!log.register_quest(q1));  // Duplicate rejected.
    CHECK(log.state_of("slay_slimes") == QuestState::NotStarted);

    // Cannot advance before starting.
    CHECK(!log.advance_objective("slay_slimes", "kill_slimes", 1u));

    CHECK(log.start_quest("slay_slimes"));
    CHECK(!log.start_quest("slay_slimes"));  // Already active.
    CHECK(log.state_of("slay_slimes") == QuestState::Active);

    // Partial progress.
    CHECK(log.advance_objective("slay_slimes", "kill_slimes", 2u));
    CHECK(log.state_of("slay_slimes") == QuestState::Active);
    CHECK(!log.advance_objective("slay_slimes", "missing_obj", 1u));

    // Over-advancing clamps to target; still needs second objective.
    CHECK(log.advance_objective("slay_slimes", "kill_slimes", 10u));
    const Quest* q1_ptr = log.find_quest("slay_slimes");
    CHECK(q1_ptr != nullptr);
    CHECK(q1_ptr->objectives[0].current == 3u);
    CHECK(log.state_of("slay_slimes") == QuestState::Active);

    // Completing final objective auto-completes the quest.
    CHECK(log.advance_objective("slay_slimes", "collect_gel", 2u));
    CHECK(log.state_of("slay_slimes") == QuestState::Completed);

    // Completed quests cannot be failed or advanced further.
    CHECK(!log.fail_quest("slay_slimes"));
    CHECK(!log.advance_objective("slay_slimes", "collect_gel", 1u));

    // Direct start_quest overload + fail_quest.
    CHECK(log.start_quest("escort_merchant", {Objective{"reach_town", 0u, 1u}}, "Escort"));
    CHECK(log.state_of("escort_merchant") == QuestState::Active);
    CHECK(log.fail_quest("escort_merchant"));
    CHECK(log.state_of("escort_merchant") == QuestState::Failed);
    CHECK(!log.advance_objective("escort_merchant", "reach_town", 1u));
}

void test_loot_table_and_pity() {
    LootTable empty_table;
    PCG32 empty_rng(42u);
    u32 empty_pity = 0u;
    CHECK(!empty_table.roll(empty_rng, empty_pity, 5u).has_value());

    LootTable table;
    CHECK(!table.add_entry(LootEntry{"", Rarity::Common, 1.0f}));
    CHECK(!table.add_entry(LootEntry{"bad_weight", Rarity::Common, 0.0f}));
    CHECK(!table.add_entry(LootEntry{"nan_weight", Rarity::Common, std::numeric_limits<f32>::quiet_NaN()}));

    // Heavily weighted toward Common so pity timer is exercised reliably.
    CHECK(table.add_entry(LootEntry{"rusty_dagger", Rarity::Common, 90.0f}));
    CHECK(table.add_entry(LootEntry{"iron_sword", Rarity::Uncommon, 9.0f}));
    CHECK(table.add_entry(LootEntry{"sapphire_blade", Rarity::Rare, 0.8f}));
    CHECK(table.add_entry(LootEntry{"dragon_axe", Rarity::Epic, 0.15f}));
    CHECK(table.add_entry(LootEntry{"sunfire_relic", Rarity::Legendary, 0.05f}));

    // Determinism check: identical seeds produce identical roll streams.
    PCG32 rng_a(1337u, 99u);
    PCG32 rng_b(1337u, 99u);
    u32 pity_a = 0u;
    u32 pity_b = 0u;
    constexpr u32 kPityThreshold = 5u;

    for (u32 i = 0u; i < 64u; ++i) {
        const u32 pity_before = pity_a;
        const auto drop_a = table.roll(rng_a, pity_a, kPityThreshold);
        const auto drop_b = table.roll(rng_b, pity_b, kPityThreshold);

        CHECK(drop_a.has_value());
        CHECK(drop_b.has_value());
        CHECK(drop_a->item_id == drop_b->item_id);
        CHECK(drop_a->rarity == drop_b->rarity);
        CHECK(pity_a == pity_b);

        if (pity_before >= kPityThreshold) {
            CHECK(static_cast<u8>(drop_a->rarity) >= static_cast<u8>(Rarity::Rare));
            CHECK(pity_a == 0u);
        }
        // Pity counter must never exceed threshold after a roll that started at threshold.
        CHECK(pity_a <= kPityThreshold);
    }

    // Direct Epic pity guarantee check.
    PCG32 epic_rng(777u);
    u32 epic_pity = 10u;
    const auto epic_drop = table.roll(epic_rng, epic_pity, 10u, Rarity::Epic);
    CHECK(epic_drop.has_value());
    CHECK(static_cast<u8>(epic_drop->rarity) >= static_cast<u8>(Rarity::Epic));
    CHECK(epic_pity == 0u);
}

void test_stat_sheet_buffs_and_dot() {
    StatSheet sheet;
    sheet.set_base_stat("attack", 100.0f);
    sheet.set_base_stat("armor", 50.0f);

    CHECK(approx_eq(sheet.effective_stat("attack"), 100.0f));
    CHECK(approx_eq(sheet.effective_stat("unknown"), 0.0f));

    // Reject expired/invalid duration effects.
    CHECK(!sheet.apply_effect(StatusEffect{"zero_dur", "attack", 10.0f, 0.0f, 0.0f, 0.0f}));

    // Stack two distinct buffs on attack:
    // base=100, flat=+20 -> 120; pct=+0.25 + (-0.05) = +0.20 -> 120 * 1.20 = 144.
    CHECK(sheet.apply_effect(StatusEffect{"might_elixir", "attack", 20.0f, 0.25f, 3.0f, 0.0f}));
    CHECK(sheet.apply_effect(StatusEffect{"fatigue", "attack", 0.0f, -0.05f, 1.5f, 0.0f}));
    // Add a poison DoT on health (no stat mod, 10 dps for 2.0s).
    CHECK(sheet.apply_effect(StatusEffect{"poison", "", 0.0f, 0.0f, 2.0f, 10.0f}));

    CHECK(approx_eq(sheet.effective_stat("attack"), 144.0f));
    CHECK(sheet.effects().size() == 3u);

    // Refreshing an existing effect ID replaces rather than duplicating it.
    CHECK(sheet.apply_effect(StatusEffect{"might_elixir", "attack", 20.0f, 0.25f, 4.0f, 0.0f}));
    CHECK(sheet.effects().size() == 3u);

    // Tick 1.0s: all 3 effects remain active; poison deals 10.0 damage.
    f32 dot = 0.0f;
    sheet.tick(1.0f, dot);
    CHECK(approx_eq(dot, 10.0f));
    CHECK(sheet.effects().size() == 3u);
    CHECK(approx_eq(sheet.effective_stat("attack"), 144.0f));

    // Tick 1.5s:
    // - fatigue had 0.5s left -> expires
    // - poison had 1.0s left -> deals 1.0 * 10 = 10.0 damage (clamped, not 15.0) -> expires
    // - might_elixir had 3.0s left -> 1.5s left, attack = (100 + 20) * 1.25 = 150.0
    sheet.tick(1.5f, dot);
    CHECK(approx_eq(dot, 10.0f));
    CHECK(sheet.effects().size() == 1u);
    CHECK(sheet.has_effect("might_elixir"));
    CHECK(!sheet.has_effect("fatigue"));
    CHECK(!sheet.has_effect("poison"));
    CHECK(approx_eq(sheet.effective_stat("attack"), 150.0f));

    // Tick 2.0s: might_elixir expires cleanly, attack returns to base 100.0.
    sheet.tick(2.0f, dot);
    CHECK(approx_eq(dot, 0.0f));
    CHECK(sheet.effects().empty());
    CHECK(approx_eq(sheet.effective_stat("attack"), 100.0f));

    // Invalid dt safety.
    sheet.tick(-1.0f, dot);
    CHECK(approx_eq(dot, 0.0f));
    sheet.tick(std::numeric_limits<f32>::quiet_NaN(), dot);
    CHECK(approx_eq(dot, 0.0f));
}

}  // namespace

int main() {
    test_dialogue_json_and_branching();
    test_quest_log();
    test_loot_table_and_pity();
    test_stat_sheet_buffs_and_dot();
    return ::test::finish("test_rpg_systems");
}
