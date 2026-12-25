#pragma once

#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::rpg {

// ============================================================================
// 1. Branching Dialogue Graph
// ============================================================================

using FlagSet = std::set<std::string, std::less<>>;

struct DialogueChoice {
    std::string text;
    std::string next_node;
    std::string req_flag;
    std::string set_flag;
};

struct DialogueNode {
    std::string id;
    std::string speaker;
    std::string text;
    std::vector<DialogueChoice> choices;
};

class DialogueTree {
public:
    void clear() {
        nodes_.clear();
        index_by_id_.clear();
    }

    bool add_node(DialogueNode node) {
        if (node.id.empty()) {
            return false;
        }
        if (index_by_id_.find(node.id) != index_by_id_.end()) {
            return false;
        }
        const usize idx = nodes_.size();
        std::string key = node.id;
        nodes_.push_back(std::move(node));
        index_by_id_.emplace(std::move(key), idx);
        return true;
    }

    [[nodiscard]] const DialogueNode* find_node(std::string_view id) const noexcept {
        const auto it = index_by_id_.find(id);
        if (it == index_by_id_.end()) {
            return nullptr;
        }
        return &nodes_[it->second];
    }

    [[nodiscard]] const std::vector<DialogueNode>& nodes() const noexcept { return nodes_; }
    [[nodiscard]] usize size() const noexcept { return nodes_.size(); }
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

private:
    std::vector<DialogueNode> nodes_;
    std::map<std::string, usize, std::less<>> index_by_id_;
};

class DialogueSession {
public:
    explicit DialogueSession(const DialogueTree* tree = nullptr) noexcept : tree_(tree) {}

    void bind(const DialogueTree* tree) noexcept {
        tree_ = tree;
        reset();
    }

    void reset() noexcept {
        current_node_id_.clear();
        active_ = false;
    }

    bool start(std::string_view node_id) {
        if (tree_ == nullptr) {
            reset();
            return false;
        }
        const DialogueNode* node = tree_->find_node(node_id);
        if (node == nullptr) {
            reset();
            return false;
        }
        current_node_id_ = node->id;
        active_ = true;
        return true;
    }

    [[nodiscard]] bool is_active() const noexcept { return active_; }
    [[nodiscard]] const std::string& current_node_id() const noexcept { return current_node_id_; }

    [[nodiscard]] const DialogueNode* current_node() const noexcept {
        if (!active_ || tree_ == nullptr) {
            return nullptr;
        }
        return tree_->find_node(current_node_id_);
    }

    [[nodiscard]] std::vector<const DialogueChoice*> available_choices(const FlagSet& flags) const {
        std::vector<const DialogueChoice*> result;
        const DialogueNode* node = current_node();
        if (node == nullptr) {
            return result;
        }
        result.reserve(node->choices.size());
        for (const DialogueChoice& choice : node->choices) {
            if (choice.req_flag.empty() || flags.find(choice.req_flag) != flags.end()) {
                result.push_back(&choice);
            }
        }
        return result;
    }

    bool choose(usize index, FlagSet& flags) {
        const std::vector<const DialogueChoice*> avail = available_choices(flags);
        if (index >= avail.size()) {
            return false;
        }

        const DialogueChoice& picked = *avail[index];
        if (!picked.set_flag.empty()) {
            flags.insert(picked.set_flag);
        }

        if (picked.next_node.empty()) {
            reset();
            return true;
        }

        const DialogueNode* next = (tree_ != nullptr) ? tree_->find_node(picked.next_node) : nullptr;
        if (next == nullptr) {
            reset();
            return false;
        }

        current_node_id_ = next->id;
        return true;
    }

private:
    const DialogueTree* tree_ = nullptr;
    std::string current_node_id_;
    bool active_ = false;
};

namespace detail {

inline bool read_optional_string(const geai::json::Value& obj,
                                 std::string_view key,
                                 std::string& out,
                                 std::string& err) {
    const geai::json::Value* val = obj.find(key);
    if (val == nullptr || val->is_null()) {
        out.clear();
        return true;
    }
    if (!val->is_string()) {
        err = "Expected string for field '" + std::string(key) + "'";
        return false;
    }
    out = val->as_string();
    return true;
}

}  // namespace detail

inline bool parse_dialogue_json(std::string_view text, DialogueTree& out, std::string& err) {
    geai::json::Value root;
    geai::json::ParseError parse_err;
    if (!geai::json::parse(text, root, parse_err)) {
        err = parse_err.message;
        return false;
    }

    const geai::json::Value* nodes_val = nullptr;
    if (root.is_object()) {
        nodes_val = root.find("nodes");
        if (nodes_val == nullptr || !nodes_val->is_array()) {
            err = "Dialogue JSON object must contain a 'nodes' array";
            return false;
        }
    } else if (root.is_array()) {
        nodes_val = &root;
    } else {
        err = "Dialogue JSON root must be an object with 'nodes' or an array";
        return false;
    }

    DialogueTree parsed;
    for (usize i = 0; i < nodes_val->size(); ++i) {
        const geai::json::Value& node_val = (*nodes_val)[i];
        if (!node_val.is_object()) {
            err = "Dialogue node at index " + std::to_string(i) + " must be an object";
            return false;
        }

        const geai::json::Value* id_val = node_val.find("id");
        if (id_val == nullptr || !id_val->is_string() || id_val->as_string().empty()) {
            err = "Dialogue node at index " + std::to_string(i) + " requires a non-empty string 'id'";
            return false;
        }

        DialogueNode node;
        node.id = id_val->as_string();
        if (!detail::read_optional_string(node_val, "speaker", node.speaker, err) ||
            !detail::read_optional_string(node_val, "text", node.text, err)) {
            return false;
        }

        const geai::json::Value* choices_val = node_val.find("choices");
        if (choices_val != nullptr && !choices_val->is_null()) {
            if (!choices_val->is_array()) {
                err = "Dialogue node '" + node.id + "' field 'choices' must be an array";
                return false;
            }
            node.choices.reserve(choices_val->size());
            for (usize c = 0; c < choices_val->size(); ++c) {
                const geai::json::Value& choice_val = (*choices_val)[c];
                if (!choice_val.is_object()) {
                    err = "Choice " + std::to_string(c) + " in node '" + node.id + "' must be an object";
                    return false;
                }

                DialogueChoice choice;
                const geai::json::Value* text_val = choice_val.find("text");
                if (text_val == nullptr || !text_val->is_string()) {
                    err = "Choice " + std::to_string(c) + " in node '" + node.id + "' requires a string 'text'";
                    return false;
                }
                choice.text = text_val->as_string();

                if (!detail::read_optional_string(choice_val, "next_node", choice.next_node, err) ||
                    !detail::read_optional_string(choice_val, "req_flag", choice.req_flag, err) ||
                    !detail::read_optional_string(choice_val, "set_flag", choice.set_flag, err)) {
                    return false;
                }
                node.choices.push_back(std::move(choice));
            }
        }

        if (!parsed.add_node(std::move(node))) {
            err = "Duplicate dialogue node id '" + id_val->as_string() + "'";
            return false;
        }
    }

    out = std::move(parsed);
    err.clear();
    return true;
}

// ============================================================================
// 2. Quest & Objective Tracker
// ============================================================================

enum class QuestState : u8 {
    NotStarted = 0,
    Active,
    Completed,
    Failed,
};

struct Objective {
    std::string id;
    u32 current = 0u;
    u32 target = 1u;

    [[nodiscard]] bool is_complete() const noexcept { return current >= target; }
};

struct Quest {
    std::string id;
    std::string title;
    QuestState state = QuestState::NotStarted;
    std::vector<Objective> objectives;
};

class QuestLog {
public:
    void clear() {
        quests_.clear();
        index_by_id_.clear();
    }

    bool register_quest(Quest quest) {
        if (quest.id.empty()) {
            return false;
        }
        if (index_by_id_.find(quest.id) != index_by_id_.end()) {
            return false;
        }
        const usize idx = quests_.size();
        std::string key = quest.id;
        quests_.push_back(std::move(quest));
        index_by_id_.emplace(std::move(key), idx);
        return true;
    }

    bool start_quest(std::string_view quest_id) {
        Quest* quest = find_quest_mut(quest_id);
        if (quest == nullptr || quest->state != QuestState::NotStarted) {
            return false;
        }
        quest->state = QuestState::Active;
        check_auto_complete(*quest);
        return true;
    }

    bool start_quest(std::string quest_id,
                     std::vector<Objective> objectives,
                     std::string title = {}) {
        Quest quest;
        quest.id = std::move(quest_id);
        quest.title = std::move(title);
        quest.state = QuestState::NotStarted;
        quest.objectives = std::move(objectives);
        const std::string id_copy = quest.id;
        if (!register_quest(std::move(quest))) {
            return false;
        }
        return start_quest(id_copy);
    }

    bool advance_objective(std::string_view quest_id, std::string_view obj_id, u32 delta = 1u) {
        Quest* quest = find_quest_mut(quest_id);
        if (quest == nullptr || quest->state != QuestState::Active) {
            return false;
        }

        Objective* target_obj = nullptr;
        for (Objective& obj : quest->objectives) {
            if (obj.id == obj_id) {
                target_obj = &obj;
                break;
            }
        }
        if (target_obj == nullptr) {
            return false;
        }

        const u64 sum = static_cast<u64>(target_obj->current) + static_cast<u64>(delta);
        const u64 capped = (sum > static_cast<u64>(target_obj->target))
                               ? static_cast<u64>(target_obj->target)
                               : sum;
        target_obj->current = static_cast<u32>(capped);

        check_auto_complete(*quest);
        return true;
    }

    bool fail_quest(std::string_view quest_id) {
        Quest* quest = find_quest_mut(quest_id);
        if (quest == nullptr || quest->state != QuestState::Active) {
            return false;
        }
        quest->state = QuestState::Failed;
        return true;
    }

    [[nodiscard]] QuestState state_of(std::string_view quest_id) const noexcept {
        const Quest* quest = find_quest(quest_id);
        return (quest != nullptr) ? quest->state : QuestState::NotStarted;
    }

    [[nodiscard]] const Quest* find_quest(std::string_view quest_id) const noexcept {
        const auto it = index_by_id_.find(quest_id);
        if (it == index_by_id_.end()) {
            return nullptr;
        }
        return &quests_[it->second];
    }

    [[nodiscard]] const std::vector<Quest>& quests() const noexcept { return quests_; }
    [[nodiscard]] usize size() const noexcept { return quests_.size(); }

private:
    Quest* find_quest_mut(std::string_view quest_id) noexcept {
        const auto it = index_by_id_.find(quest_id);
        if (it == index_by_id_.end()) {
            return nullptr;
        }
        return &quests_[it->second];
    }

    static void check_auto_complete(Quest& quest) noexcept {
        if (quest.state != QuestState::Active || quest.objectives.empty()) {
            return;
        }
        for (const Objective& obj : quest.objectives) {
            if (!obj.is_complete()) {
                return;
            }
        }
        quest.state = QuestState::Completed;
    }

    std::vector<Quest> quests_;
    std::map<std::string, usize, std::less<>> index_by_id_;
};

// ============================================================================
// 3. Weighted Loot Table with Pity Timer
// ============================================================================

enum class Rarity : u8 {
    Common = 0,
    Uncommon,
    Rare,
    Epic,
    Legendary,
};

struct LootEntry {
    std::string item_id;
    Rarity rarity = Rarity::Common;
    f32 weight = 1.0f;
};

class LootTable {
public:
    void clear() { entries_.clear(); }

    bool add_entry(LootEntry entry) {
        if (entry.item_id.empty() || !std::isfinite(entry.weight) || entry.weight <= 0.0f) {
            return false;
        }
        entries_.push_back(std::move(entry));
        return true;
    }

    [[nodiscard]] const std::vector<LootEntry>& entries() const noexcept { return entries_; }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] usize size() const noexcept { return entries_.size(); }

    // Deterministic weighted roll. When pity_counter >= pity_threshold, restricts
    // selection to entries with rarity >= pity_min_rarity (default: Rare).
    // Resets pity_counter to 0 upon rolling an item of rarity >= pity_min_rarity,
    // otherwise increments pity_counter (saturating).
    [[nodiscard]] std::optional<LootEntry> roll(PCG32& rng,
                                                u32& pity_counter,
                                                u32 pity_threshold,
                                                Rarity pity_min_rarity = Rarity::Rare) const {
        if (entries_.empty()) {
            return std::nullopt;
        }

        const bool pity_triggered = (pity_counter >= pity_threshold);
        const u8 min_pity_u8 = static_cast<u8>(pity_min_rarity);

        bool use_pity_filter = false;
        if (pity_triggered) {
            for (const LootEntry& e : entries_) {
                if (static_cast<u8>(e.rarity) >= min_pity_u8 &&
                    std::isfinite(e.weight) && e.weight > 0.0f) {
                    use_pity_filter = true;
                    break;
                }
            }
        }

        f64 total_weight = 0.0;
        for (const LootEntry& e : entries_) {
            if (!std::isfinite(e.weight) || e.weight <= 0.0f) {
                continue;
            }
            if (use_pity_filter && static_cast<u8>(e.rarity) < min_pity_u8) {
                continue;
            }
            total_weight += static_cast<f64>(e.weight);
        }

        if (total_weight <= 0.0) {
            return std::nullopt;
        }

        const f64 target = static_cast<f64>(rng.next_f32()) * total_weight;
        f64 accum = 0.0;
        const LootEntry* picked = nullptr;

        for (const LootEntry& e : entries_) {
            if (!std::isfinite(e.weight) || e.weight <= 0.0f) {
                continue;
            }
            if (use_pity_filter && static_cast<u8>(e.rarity) < min_pity_u8) {
                continue;
            }
            picked = &e;
            accum += static_cast<f64>(e.weight);
            if (accum > target) {
                break;
            }
        }

        if (picked == nullptr) {
            return std::nullopt;
        }

        if (static_cast<u8>(picked->rarity) >= min_pity_u8) {
            pity_counter = 0u;
        } else if (pity_counter < std::numeric_limits<u32>::max()) {
            ++pity_counter;
        }

        return *picked;
    }

private:
    std::vector<LootEntry> entries_;
};

// ============================================================================
// 4. Stat Sheet & Timed Buffs / Debuffs
// ============================================================================

struct StatusEffect {
    std::string id;
    std::string stat;
    f32 flat_mod = 0.0f;
    f32 pct_mod = 0.0f;
    f32 remaining_sec = 0.0f;
    f32 tick_dps = 0.0f;
};

class StatSheet {
public:
    void clear() {
        base_stats_.clear();
        effects_.clear();
    }

    void set_base_stat(std::string name, f32 value) {
        if (name.empty()) {
            return;
        }
        const f32 clean = std::isfinite(value) ? value : 0.0f;
        base_stats_[std::move(name)] = clean;
    }

    [[nodiscard]] f32 base_stat(std::string_view name) const noexcept {
        const auto it = base_stats_.find(name);
        if (it == base_stats_.end()) {
            return 0.0f;
        }
        return it->second;
    }

    [[nodiscard]] bool has_stat(std::string_view name) const noexcept {
        return base_stats_.find(name) != base_stats_.end();
    }

    // Applies a timed status effect. If allow_duplicate_id is false (default) and
    // an effect with the same non-empty id already exists, it is refreshed/replaced.
    bool apply_effect(StatusEffect effect, bool allow_duplicate_id = false) {
        if (!std::isfinite(effect.remaining_sec) || effect.remaining_sec <= 0.0f) {
            return false;
        }
        if (!std::isfinite(effect.flat_mod)) {
            effect.flat_mod = 0.0f;
        }
        if (!std::isfinite(effect.pct_mod)) {
            effect.pct_mod = 0.0f;
        }
        if (!std::isfinite(effect.tick_dps)) {
            effect.tick_dps = 0.0f;
        }

        if (!allow_duplicate_id && !effect.id.empty()) {
            for (StatusEffect& existing : effects_) {
                if (existing.id == effect.id) {
                    existing = std::move(effect);
                    return true;
                }
            }
        }

        effects_.push_back(std::move(effect));
        return true;
    }

    bool remove_effect(std::string_view id) {
        const usize before = effects_.size();
        std::erase_if(effects_, [id](const StatusEffect& e) { return e.id == id; });
        return effects_.size() != before;
    }

    [[nodiscard]] bool has_effect(std::string_view id) const noexcept {
        for (const StatusEffect& e : effects_) {
            if (e.id == id) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] const std::vector<StatusEffect>& effects() const noexcept { return effects_; }
    void clear_effects() noexcept { effects_.clear(); }

    // Effective stat formula: (base + sum(flat_mod)) * (1 + sum(pct_mod)).
    [[nodiscard]] f32 effective_stat(std::string_view name) const noexcept {
        const f32 base = base_stat(name);
        f32 flat_sum = 0.0f;
        f32 pct_sum = 0.0f;

        for (const StatusEffect& e : effects_) {
            if (e.stat == name && e.remaining_sec > 0.0f) {
                flat_sum += e.flat_mod;
                pct_sum += e.pct_mod;
            }
        }

        const f32 result = (base + flat_sum) * (1.0f + pct_sum);
        return std::isfinite(result) ? result : 0.0f;
    }

    // Advances timers by dt seconds, accumulates DoT/HoT damage over each effect's
    // active duration within dt, and removes expired effects.
    void tick(f32 dt, f32& out_dot_damage) {
        out_dot_damage = 0.0f;
        if (!std::isfinite(dt) || dt <= 0.0f) {
            return;
        }

        f64 dot_accum = 0.0;
        for (StatusEffect& e : effects_) {
            if (e.remaining_sec <= 0.0f) {
                continue;
            }
            const f32 active_dt = (e.remaining_sec < dt) ? e.remaining_sec : dt;
            dot_accum += static_cast<f64>(e.tick_dps) * static_cast<f64>(active_dt);
            e.remaining_sec -= dt;
        }

        std::erase_if(effects_, [](const StatusEffect& e) { return e.remaining_sec <= 0.0f; });

        const f32 total_dot = static_cast<f32>(dot_accum);
        out_dot_damage = std::isfinite(total_dot) ? total_dot : 0.0f;
    }

private:
    std::map<std::string, f32, std::less<>> base_stats_;
    std::vector<StatusEffect> effects_;
};

}  // namespace geai::rpg
