#pragma once

#include "geai/json.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace geai::scene {

// ============================================================================
// Agent-Native Scene Graph, Prefabs, Atomic RFC 6902 Patching & Rollback
//
// Replaces human drag-and-drop Unity Hierarchy / Godot Scene Tree with a
// flat UUID-addressed, schema-validated JSON DAG that AI agents can patch
// atomically and roll back deterministically.
// ============================================================================

struct Transform3D {
    f32 pos[3]{0.0f, 0.0f, 0.0f};
    f32 rot_deg[3]{0.0f, 0.0f, 0.0f};
    f32 scale[3]{1.0f, 1.0f, 1.0f};
};

struct EntityNode {
    std::string uuid;
    std::string name;
    std::string parent_uuid;  // Empty = root
    std::string prefab;       // Optional prefab id
    std::string mesh;         // Optional mesh id / path
    std::string material;     // Optional material id
    std::string texture;      // Optional texture id
    Transform3D transform{};
    bool active = true;
    std::vector<std::string> tags;
};

struct PrefabDef {
    std::string id;
    std::string mesh;
    std::string material;
    std::string texture;
    Transform3D default_transform{};
    std::vector<std::string> tags;
};

struct SceneDoc {
    std::string name = "untitled_scene";
    std::string style;
    std::vector<PrefabDef> prefabs;
    std::vector<EntityNode> entities;
};

struct SceneValidationReport {
    bool ok = true;
    std::vector<std::string> errors;
    usize entity_count = 0u;
    usize prefab_count = 0u;
};

namespace detail {

inline bool parse_vec3(const json::Value* obj, std::string_view key, f32 (&out)[3], bool required = false) {
    if (!obj || !obj->is_object()) return !required;
    const json::Value* arr = obj->find(key);
    if (!arr) return !required;
    if (!arr->is_array() || arr->size() != 3u) return false;
    for (usize i = 0u; i < 3u; ++i) {
        if (!(*arr)[i].is_number()) return false;
        const f32 v = static_cast<f32>((*arr)[i].as_number());
        if (!std::isfinite(v)) return false;
        out[i] = v;
    }
    return true;
}

inline bool parse_transform(const json::Value* obj, Transform3D& out) {
    if (!obj) return true;
    if (!obj->is_object()) return false;
    if (!parse_vec3(obj, "position", out.pos, false)) return false;
    if (!parse_vec3(obj, "rotation", out.rot_deg, false)) return false;
    if (!parse_vec3(obj, "scale", out.scale, false)) return false;
    return true;
}

inline void parse_tags(const json::Value* obj, std::vector<std::string>& out) {
    if (!obj || !obj->is_object()) return;
    const json::Value* arr = obj->find("tags");
    if (!arr || !arr->is_array()) return;
    for (usize i = 0u; i < arr->size(); ++i) {
        if ((*arr)[i].is_string()) {
            out.push_back((*arr)[i].as_string());
        }
    }
}

}  // namespace detail

inline bool parse_scene_value(const json::Value& root, SceneDoc& out, SceneValidationReport& rep) {
    rep = SceneValidationReport{};
    out = SceneDoc{};

    if (!root.is_object()) {
        rep.ok = false;
        rep.errors.emplace_back("Scene root must be a JSON object");
        return false;
    }

    if (const json::Value* n = root.find("name"); n && n->is_string()) {
        out.name = n->as_string();
    }
    if (const json::Value* st = root.find("style"); st && st->is_string()) {
        out.style = st->as_string();
    }

    std::unordered_set<std::string> prefab_ids;
    if (const json::Value* pfs = root.find("prefabs"); pfs) {
        if (!pfs->is_array()) {
            rep.errors.emplace_back("'prefabs' must be an array");
        } else {
            for (usize i = 0u; i < pfs->size(); ++i) {
                const json::Value& pf = (*pfs)[i];
                if (!pf.is_object()) {
                    rep.errors.push_back("prefabs[" + std::to_string(i) + "] must be an object");
                    continue;
                }
                PrefabDef d{};
                d.id = std::string(pf.string_at("id"));
                if (d.id.empty()) {
                    rep.errors.push_back("prefabs[" + std::to_string(i) + "] missing non-empty 'id'");
                    continue;
                }
                if (!prefab_ids.insert(d.id).second) {
                    rep.errors.push_back("Duplicate prefab id: " + d.id);
                    continue;
                }
                d.mesh = std::string(pf.string_at("mesh"));
                d.material = std::string(pf.string_at("material"));
                d.texture = std::string(pf.string_at("texture"));
                if (!detail::parse_transform(pf.find("transform"), d.default_transform)) {
                    rep.errors.push_back("Invalid transform in prefab: " + d.id);
                }
                detail::parse_tags(&pf, d.tags);
                out.prefabs.push_back(std::move(d));
            }
        }
    }

    std::unordered_map<std::string, usize> uuid_to_idx;
    const json::Value* ents = root.find("entities");
    if (!ents || !ents->is_array()) {
        rep.errors.emplace_back("Scene missing required 'entities' array");
    } else {
        for (usize i = 0u; i < ents->size(); ++i) {
            const json::Value& ev = (*ents)[i];
            if (!ev.is_object()) {
                rep.errors.push_back("entities[" + std::to_string(i) + "] must be an object");
                continue;
            }
            EntityNode node{};
            node.uuid = std::string(ev.string_at("uuid"));
            if (node.uuid.empty()) {
                rep.errors.push_back("entities[" + std::to_string(i) + "] missing non-empty 'uuid'");
                continue;
            }
            if (!uuid_to_idx.emplace(node.uuid, out.entities.size()).second) {
                rep.errors.push_back("Duplicate entity uuid: " + node.uuid);
                continue;
            }
            node.name = std::string(ev.string_at("name"));
            node.parent_uuid = std::string(ev.string_at("parent_uuid"));
            node.prefab = std::string(ev.string_at("prefab"));
            node.mesh = std::string(ev.string_at("mesh"));
            node.material = std::string(ev.string_at("material"));
            node.texture = std::string(ev.string_at("texture"));
            if (const json::Value* av = ev.find("active"); av && av->is_bool()) {
                node.active = av->as_bool();
            }
            if (!detail::parse_transform(ev.find("transform"), node.transform)) {
                rep.errors.push_back("Invalid transform in entity: " + node.uuid);
            }
            detail::parse_tags(&ev, node.tags);

            if (!node.prefab.empty() && prefab_ids.find(node.prefab) == prefab_ids.end()) {
                rep.errors.push_back("Entity '" + node.uuid + "' references unknown prefab: " + node.prefab);
            }
            out.entities.push_back(std::move(node));
        }
    }

    // Validate parent references and detect hierarchy cycles (must be a strict DAG)
    for (usize i = 0u; i < out.entities.size(); ++i) {
        const auto& e = out.entities[i];
        if (e.parent_uuid.empty()) continue;
        if (uuid_to_idx.find(e.parent_uuid) == uuid_to_idx.end()) {
            rep.errors.push_back("Entity '" + e.uuid + "' has missing parent_uuid: " + e.parent_uuid);
            continue;
        }
        // Walk ancestors up to N steps to detect cycles
        std::string cur = e.parent_uuid;
        for (usize step = 0u; step <= out.entities.size(); ++step) {
            if (cur == e.uuid) {
                rep.errors.push_back("Scene hierarchy cycle detected involving entity: " + e.uuid);
                break;
            }
            const auto it = uuid_to_idx.find(cur);
            if (it == uuid_to_idx.end()) break;
            cur = out.entities[it->second].parent_uuid;
            if (cur.empty()) break;
        }
    }

    rep.entity_count = out.entities.size();
    rep.prefab_count = out.prefabs.size();
    rep.ok = rep.errors.empty();
    return rep.ok;
}

inline bool parse_scene_json(std::string_view text, SceneDoc& out, SceneValidationReport& rep) {
    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr)) {
        rep = SceneValidationReport{};
        rep.ok = false;
        rep.errors.push_back("JSON parse error at line " + std::to_string(perr.line) + ": " + perr.message);
        return false;
    }
    return parse_scene_value(root, out, rep);
}

// Atomic RFC 6902 patch with full schema & DAG validation gate (all-or-nothing).
inline bool apply_scene_patch_json(std::string_view scene_text,
                                   std::string_view patch_text,
                                   std::string& out_patched_json,
                                   SceneValidationReport& rep) {
    rep = SceneValidationReport{};
    json::Value doc;
    json::ParseError perr{};
    if (!json::parse(scene_text, doc, perr)) {
        rep.ok = false;
        rep.errors.push_back("Scene JSON parse error: " + perr.message);
        return false;
    }
    json::Value ops;
    if (!json::parse(patch_text, ops, perr)) {
        rep.ok = false;
        rep.errors.push_back("Patch JSON parse error: " + perr.message);
        return false;
    }

    json::Value candidate = doc;
    json::PatchError patch_err{};
    if (!json::apply_patch(candidate, ops, patch_err)) {
        rep.ok = false;
        rep.errors.push_back("RFC 6902 patch failed at " + patch_err.path + ": " + patch_err.message);
        return false;
    }

    SceneDoc validated{};
    if (!parse_scene_value(candidate, validated, rep)) {
        return false;  // Reject invalid patched scene atomically
    }

    out_patched_json = json::dump(candidate, 2) + "\n";
    return true;
}

// Transactional rollback history for agent scene mutations
class SceneHistory {
public:
    void commit(std::string scene_json) {
        snapshots_.push_back(std::move(scene_json));
    }

    bool rollback(usize steps, std::string& out_scene_json) {
        if (snapshots_.empty() || steps >= snapshots_.size()) {
            return false;
        }
        snapshots_.resize(snapshots_.size() - steps);
        out_scene_json = snapshots_.back();
        return true;
    }

    usize size() const noexcept { return snapshots_.size(); }

private:
    std::vector<std::string> snapshots_;
};

}  // namespace geai::scene
