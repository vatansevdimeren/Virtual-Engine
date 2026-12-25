#pragma once

#include "geai/anim.hpp"
#include "geai/input_map.hpp"
#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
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
            st.start_tick = sv.find("start_tick") ? static_cast<u32>(std::max(0.0, sv.find("start_tick")->as_number())) : 0u;
            st.end_tick = sv.find("end_tick") ? static_cast<u32>(std::max(0.0, sv.find("end_tick")->as_number())) : st.start_tick;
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
            if (const json::Value* mx = sv.find("mouse_world_x"); mx && mx->is_number()) {
                st.mouse_world_x = static_cast<f32>(mx->as_number());
            }
            if (const json::Value* my = sv.find("mouse_world_y"); my && my->is_number()) {
                st.mouse_world_y = static_cast<f32>(my->as_number());
            }
            out.steps.push_back(st);
        }
    }

    if (const json::Value* asrt = root.find("assertions"); asrt && asrt->is_object()) {
        if (const json::Value* v = asrt->find("min_quads"); v && v->is_number())
            out.assertions.min_quads = static_cast<u32>(std::max(0.0, v->as_number()));
        if (const json::Value* v = asrt->find("min_meshes_3d"); v && v->is_number())
            out.assertions.min_meshes_3d = static_cast<u32>(std::max(0.0, v->as_number()));
        if (const json::Value* v = asrt->find("min_lights"); v && v->is_number())
            out.assertions.min_lights = static_cast<u32>(std::max(0.0, v->as_number()));
        if (const json::Value* v = asrt->find("min_sfx"); v && v->is_number())
            out.assertions.min_sfx = static_cast<u32>(std::max(0.0, v->as_number()));
        if (const json::Value* v = asrt->find("max_anomalies"); v && v->is_number())
            out.assertions.max_anomalies = static_cast<u32>(std::max(0.0, v->as_number()));
        if (const json::Value* v = asrt->find("require_state_change"); v && v->is_bool())
            out.assertions.require_state_change = v->as_bool();
        if (const json::Value* v = asrt->find("require_deterministic"); v && v->is_bool())
            out.assertions.require_deterministic = v->as_bool();
    }

    return true;
}

}  // namespace geai::sequencer
