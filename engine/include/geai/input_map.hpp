#pragma once

#include "geai/json.hpp"
#include "geai/module_api.h"
#include "geai/types.hpp"

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geai::input {

// ============================================================================
// Declarative Input Action Map (input_map.json)
// Replaces hardcoded key checks with AI-authorable action->binding tables.
// ============================================================================

struct ActionBinding {
    std::string action;               // e.g. "move_left", "fire", "jump"
    u32 button_bit = 0u;              // GeaiButtonBit (0 if mouse-only)
    u32 mouse_bit = 0u;               // GeaiMouseButtonBit (0 if keyboard/pad)
    std::vector<std::string> keys;    // e.g. ["A", "Left", "GamepadLeft"]
};

struct InputMap {
    std::string name = "default_controls";
    std::vector<ActionBinding> bindings;
};

inline bool resolve_standard_button(std::string_view action, u32& out_btn, u32& out_mouse) noexcept {
    out_btn = 0u;
    out_mouse = 0u;
    if (action == "move_left" || action == "left") { out_btn = GEAI_BTN_LEFT; return true; }
    if (action == "move_right" || action == "right") { out_btn = GEAI_BTN_RIGHT; return true; }
    if (action == "move_up" || action == "up") { out_btn = GEAI_BTN_UP; return true; }
    if (action == "move_down" || action == "down") { out_btn = GEAI_BTN_DOWN; return true; }
    if (action == "fire" || action == "action" || action == "attack") { out_btn = GEAI_BTN_ACTION; return true; }
    if (action == "dash" || action == "sprint") { out_btn = GEAI_BTN_DASH; return true; }
    if (action == "jump") { out_btn = GEAI_BTN_JUMP; return true; }
    if (action == "interact" || action == "use") { out_btn = GEAI_BTN_INTERACT; return true; }
    if (action == "pause" || action == "menu") { out_btn = GEAI_BTN_PAUSE; return true; }
    if (action == "primary_mouse" || action == "lmb") { out_mouse = GEAI_MOUSE_LMB; return true; }
    if (action == "secondary_mouse" || action == "rmb") { out_mouse = GEAI_MOUSE_RMB; return true; }
    return false;
}

inline bool is_valid_key_token(std::string_view k) noexcept {
    if (k.empty() || k.size() > 24u) return false;
    if (k.size() == 1u) {
        const unsigned char c = static_cast<unsigned char>(k[0]);
        return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    }
    return k == "Left" || k == "Right" || k == "Up" || k == "Down" ||
           k == "Space" || k == "Shift" || k == "Ctrl" || k == "Alt" ||
           k == "Enter" || k == "Escape" || k == "Tab" ||
           k == "LMB" || k == "RMB" ||
           k == "GamepadA" || k == "GamepadB" || k == "GamepadX" || k == "GamepadY" ||
           k == "GamepadLeft" || k == "GamepadRight" || k == "GamepadUp" || k == "GamepadDown" ||
           k == "GamepadRT" || k == "GamepadLT";
}

inline bool parse_input_map_json(std::string_view text, InputMap& out, std::string& out_error) {
    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr) || !root.is_object()) {
        out_error = "Invalid input_map JSON: " + perr.message;
        return false;
    }

    out = InputMap{};
    if (const json::Value* n = root.find("name"); n && n->is_string() && !n->as_string().empty()) {
        out.name = n->as_string();
    }

    const json::Value* actions = root.find("actions");
    if (!actions || !actions->is_object() || actions->size() == 0u) {
        out_error = "input_map missing non-empty 'actions' object";
        return false;
    }

    for (usize i = 0u; i < actions->size(); ++i) {
        const std::string& act_name = actions->keys()[i];
        const json::Value& keys_arr = (*actions)[i];
        if (!keys_arr.is_array() || keys_arr.size() == 0u) {
            out_error = "Action '" + act_name + "' must map to a non-empty array of key names";
            return false;
        }
        ActionBinding ab{};
        ab.action = act_name;
        if (!resolve_standard_button(act_name, ab.button_bit, ab.mouse_bit)) {
            out_error = "Unknown standard action: " + act_name;
            return false;
        }
        for (usize k = 0u; k < keys_arr.size(); ++k) {
            if (!keys_arr[k].is_string() || !is_valid_key_token(keys_arr[k].as_string())) {
                out_error = "Invalid key token in action '" + act_name + "'";
                return false;
            }
            ab.keys.push_back(keys_arr[k].as_string());
        }
        out.bindings.push_back(std::move(ab));
    }
    return true;
}

inline u32 resolve_action_mask(const InputMap& map, const std::vector<std::string>& pressed_keys) noexcept {
    u32 mask = 0u;
    for (const auto& b : map.bindings) {
        for (const auto& bound_k : b.keys) {
            for (const auto& pk : pressed_keys) {
                if (bound_k == pk) {
                    mask |= b.button_bit;
                    break;
                }
            }
        }
    }
    return mask;
}

}  // namespace geai::input
