#pragma once

#include "geai/anim.hpp"
#include "geai/input_map.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace geai::sequencer {

// ============================================================================
// Declarative Cutscene / Camera / Cue Timeline (timeline.json)
// Replaces human Unity Timeline / Unreal Sequencer for AI agents.
// ============================================================================

struct Keyframe {
    f32 time_sec = 0.0f;
    f32 value = 0.0f;
    anim::Ease ease = anim::Ease::InOutQuad;
};

struct TimelineTrack {
    std::string target;  // e.g. "camera.x", "camera.zoom", "bloom.intensity"
    std::vector<Keyframe> keys;
};

struct Timeline {
    std::string name = "cutscene";
    f32 duration_sec = 1.0f;
    std::vector<TimelineTrack> tracks;

    f32 evaluate(std::string_view target, f32 time_sec, f32 fallback = 0.0f) const noexcept {
        for (const auto& tr : tracks) {
            if (tr.target != target || tr.keys.empty()) continue;
            if (time_sec <= tr.keys.front().time_sec) return tr.keys.front().value;
            if (time_sec >= tr.keys.back().time_sec) return tr.keys.back().value;
            for (usize i = 0u; i + 1u < tr.keys.size(); ++i) {
                const auto& a = tr.keys[i];
                const auto& b = tr.keys[i + 1u];
                if (time_sec >= a.time_sec && time_sec <= b.time_sec) {
                    const f32 span = b.time_sec - a.time_sec;
                    const f32 t = (span > 1e-6f) ? ((time_sec - a.time_sec) / span) : 1.0f;
                    const f32 e = anim::eval_ease(a.ease, t);
                    return a.value + (b.value - a.value) * e;
                }
            }
        }
        return fallback;
    }
};

// ============================================================================
// Declarative Automated Playtest Scenario Spec (scenario.json)
// Replaces manual human QA testing with deterministic tick-based assertions.
// ============================================================================

struct ScriptedStep {
    u32 start_tick = 0u;
    u32 end_tick = 0u;
    u32 buttons = 0u;
    u32 mouse_buttons = 0u;
    f32 mouse_world_x = 0.0f;
    f32 mouse_world_y = 0.0f;
    std::vector<u8> keys;
    bool has_mouse_screen = false;
    f32 mouse_x = 0.0f;
    f32 mouse_y = 0.0f;
};

struct ScenarioAssertions {
    u32 min_quads = 0u;
    u32 min_meshes_3d = 0u;
    u32 min_lights = 0u;
    u32 min_sfx = 0u;
    u32 max_anomalies = 0u;
    bool require_state_change = true;
    bool require_deterministic = true;
};

struct ScenarioSpec {
    std::string name = "smoke_scenario";
    u32 ticks = 180u;
    std::vector<ScriptedStep> steps;
    ScenarioAssertions assertions{};
};

inline bool parse_scenario_json(std::string_view text, ScenarioSpec& out, std::string& out_error) {
    out = ScenarioSpec{};
    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr) || !root.is_object()) {
        out_error = "Invalid scenario JSON: " + perr.message;
        return false;
    }

    if (const json::Value* n = root.find("name"); n && n->is_string() && !n->as_string().empty()) {
        out.name = n->as_string();
    }
    if (const json::Value* t = root.find("ticks"); t && t->is_number()) {
        out.ticks = static_cast<u32>(std::clamp(t->as_number(), 1.0, 600000.0));
    }

    if (const json::Value* steps = root.find("inputs"); steps && steps->is_array()) {
        for (usize i = 0u; i < steps->size(); ++i) {
            const json::Value& sv = (*steps)[i];
            if (!sv.is_object()) continue;
            ScriptedStep st{};
            auto read_clamped_u32 = [](const json::Value* v, u32 fallback) noexcept -> u32 {
                if (!v || !v->is_number() || !std::isfinite(v->as_number())) return fallback;
                return static_cast<u32>(std::clamp(v->as_number(), 0.0, 4294967295.0));
            };
            st.start_tick = read_clamped_u32(sv.find("start_tick"), 0u);
            st.end_tick = read_clamped_u32(sv.find("end_tick"), st.start_tick);
            if (const json::Value* acts = sv.find("actions"); acts && acts->is_array()) {
                for (usize j = 0u; j < acts->size(); ++j) {
                    if (!(*acts)[j].is_string()) continue;
                    u32 b = 0u, m = 0u;
                    if (input::resolve_standard_button((*acts)[j].as_string(), b, m)) {
                        st.buttons |= b;
                        st.mouse_buttons |= m;
                    }
                }
            }
            if (const json::Value* bv = sv.find("buttons"); bv && bv->is_number()) {
                st.buttons |= read_clamped_u32(bv, 0u);
            }
            if (const json::Value* mb = sv.find("mouse_buttons")) {
                if (mb->is_number()) {
                    st.mouse_buttons |= read_clamped_u32(mb, 0u);
                } else if (mb->is_array()) {
                    for (usize j = 0u; j < mb->size(); ++j) {
                        if (!(*mb)[j].is_string()) continue;
                        const std::string& name = (*mb)[j].as_string();
                        if (name == "lmb" || name == "LMB" || name == "left") st.mouse_buttons |= 1u;
                        else if (name == "rmb" || name == "RMB" || name == "right") st.mouse_buttons |= 2u;
                        else if (name == "mmb" || name == "MMB" || name == "middle") st.mouse_buttons |= 4u;
                    }
                }
            }
            if (const json::Value* kv = sv.find("keys"); kv && kv->is_array()) {
                for (usize j = 0u; j < kv->size(); ++j) {
                    const json::Value& k = (*kv)[j];
                    if (k.is_number()) {
                        const double vk = k.as_number();
                        if (std::isfinite(vk) && vk >= 0.0 && vk <= 255.0) {
                            st.keys.push_back(static_cast<u8>(vk));
                        }
                    } else if (k.is_string()) {
                        const std::string& s = k.as_string();
                        if (s.size() == 1u) {
                            unsigned char ch = static_cast<unsigned char>(s[0]);
                            if (ch >= 'a' && ch <= 'z') ch = static_cast<unsigned char>(ch - 'a' + 'A');
                            if ((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == ' ') {
                                st.keys.push_back(static_cast<u8>(ch));
                            }
                        } else if (s == "SPACE" || s == "space") st.keys.push_back(0x20u);
                        else if (s == "ENTER" || s == "enter" || s == "RETURN") st.keys.push_back(0x0Du);
                        else if (s == "ESC" || s == "ESCAPE" || s == "esc") st.keys.push_back(0x1Bu);
                        else if (s == "TAB" || s == "tab") st.keys.push_back(0x09u);
                        else if (s == "SHIFT" || s == "shift") st.keys.push_back(0x10u);
                        else if (s == "CTRL" || s == "ctrl") st.keys.push_back(0x11u);
                        else if (s == "ALT" || s == "alt") st.keys.push_back(0x12u);
                        else if (s == "LEFT" || s == "left") st.keys.push_back(0x25u);
                        else if (s == "UP" || s == "up") st.keys.push_back(0x26u);
                        else if (s == "RIGHT" || s == "right") st.keys.push_back(0x27u);
                        else if (s == "DOWN" || s == "down") st.keys.push_back(0x28u);
                    }
                }
            }
            if (const json::Value* msx = sv.find("mouse_x"); msx && msx->is_number()) {
                const f32 fx = static_cast<f32>(msx->as_number());
                if (std::isfinite(fx)) {
                    st.mouse_x = fx;
                    st.has_mouse_screen = true;
                }
            }
            if (const json::Value* msy = sv.find("mouse_y"); msy && msy->is_number()) {
                const f32 fy = static_cast<f32>(msy->as_number());
                if (std::isfinite(fy)) {
                    st.mouse_y = fy;
                    st.has_mouse_screen = true;
                }
            }
            if (const json::Value* mx = sv.find("mouse_world_x"); mx && mx->is_number()) {
                const f32 fx = static_cast<f32>(mx->as_number());
                if (std::isfinite(fx)) st.mouse_world_x = fx;
            }
            if (const json::Value* my = sv.find("mouse_world_y"); my && my->is_number()) {
                const f32 fy = static_cast<f32>(my->as_number());
                if (std::isfinite(fy)) st.mouse_world_y = fy;
            }
            out.steps.push_back(st);
        }
    }

    if (const json::Value* asrt = root.find("assertions"); asrt && asrt->is_object()) {
        auto read_assert_u32 = [](const json::Value* v) noexcept -> u32 {
            return static_cast<u32>(std::clamp(v->as_number(), 0.0, 4294967295.0));
        };
        if (const json::Value* v = asrt->find("min_quads"); v && v->is_number() && std::isfinite(v->as_number()))
            out.assertions.min_quads = read_assert_u32(v);
        if (const json::Value* v = asrt->find("min_meshes_3d"); v && v->is_number() && std::isfinite(v->as_number()))
            out.assertions.min_meshes_3d = read_assert_u32(v);
        if (const json::Value* v = asrt->find("min_lights"); v && v->is_number() && std::isfinite(v->as_number()))
            out.assertions.min_lights = read_assert_u32(v);
        if (const json::Value* v = asrt->find("min_sfx"); v && v->is_number() && std::isfinite(v->as_number()))
            out.assertions.min_sfx = read_assert_u32(v);
        if (const json::Value* v = asrt->find("max_anomalies"); v && v->is_number() && std::isfinite(v->as_number()))
            out.assertions.max_anomalies = read_assert_u32(v);
        if (const json::Value* v = asrt->find("require_state_change"); v && v->is_bool())
            out.assertions.require_state_change = v->as_bool();
        if (const json::Value* v = asrt->find("require_deterministic"); v && v->is_bool())
            out.assertions.require_deterministic = v->as_bool();
    }

    return true;
}

}  // namespace geai::sequencer
