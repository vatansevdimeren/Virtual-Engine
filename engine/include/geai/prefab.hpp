#pragma once

#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::prefab {

// ============================================================================
// Declarative JSON Prefab & Entity Archetype System
//
// Supports single-prefab documents and {"prefabs": [...]} bundles, recursive
// "base" inheritance with cycle detection, deep component override merging,
// deterministic tag deduplication, and per-instance override instantiation.
// ============================================================================

inline constexpr usize kMaxInheritanceDepth = 64u;

struct PrefabSpec {
    std::string name;
    std::string base;
    json::Value components;
    std::vector<std::string> tags;
};

namespace detail {

inline void deep_merge(json::Value& dst, const json::Value& override_val) {
    if (dst.is_object() && override_val.is_object()) {
        for (usize i = 0; i < override_val.size(); ++i) {
            const std::string& key = override_val.keys()[i];
            const json::Value& src_child = override_val[i];
            if (json::Value* dst_child = dst.find(key); dst_child != nullptr) {
                if (dst_child->is_object() && src_child.is_object()) {
                    deep_merge(*dst_child, src_child);
                } else {
                    *dst_child = src_child;
                }
            } else {
                dst.set(key, src_child);
            }
        }
        return;
    }
    dst = override_val;
}

inline void deduplicate_tags_sorted(std::vector<std::string>& tags) {
    std::sort(tags.begin(), tags.end());
    tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
}

inline bool append_tags_from_json(const json::Value& tags_val,
                                  std::vector<std::string>& out_tags,
                                  std::string& out_error,
                                  const char* context) {
    if (!tags_val.is_array()) {
        out_error = std::string(context) + " must be an array of strings";
        return false;
    }
    for (usize i = 0; i < tags_val.size(); ++i) {
        if (!tags_val[i].is_string()) {
            out_error = std::string(context) + " element at index " + std::to_string(i) + " must be a string";
            return false;
        }
        out_tags.push_back(tags_val[i].as_string());
    }
    return true;
}

inline bool parse_single_prefab(const json::Value& obj, PrefabSpec& out_spec, std::string& out_error) {
    if (!obj.is_object()) {
        out_error = "Prefab definition must be a JSON object";
        return false;
    }

    const json::Value* name_val = obj.find("name");
    if (name_val == nullptr || !name_val->is_string() || name_val->as_string().empty()) {
        out_error = "Prefab definition requires a non-empty string \"name\"";
        return false;
    }

    PrefabSpec spec;
    spec.name = name_val->as_string();

    if (const json::Value* base_val = obj.find("base"); base_val != nullptr && !base_val->is_null()) {
        if (!base_val->is_string()) {
            out_error = "Prefab \"" + spec.name + "\" field \"base\" must be a string";
            return false;
        }
        spec.base = base_val->as_string();
    }

    if (const json::Value* comp_val = obj.find("components"); comp_val != nullptr && !comp_val->is_null()) {
        if (!comp_val->is_object()) {
            out_error = "Prefab \"" + spec.name + "\" field \"components\" must be an object";
            return false;
        }
        spec.components = *comp_val;
    } else {
        spec.components = json::Value::make_object();
    }

    if (const json::Value* tags_val = obj.find("tags"); tags_val != nullptr && !tags_val->is_null()) {
        if (!append_tags_from_json(*tags_val, spec.tags, out_error, "Prefab \"tags\"")) {
            return false;
        }
    }

    out_spec = std::move(spec);
    return true;
}

}  // namespace detail

class PrefabRegistry {
public:
    bool register_from_json(std::string_view json_text, std::string& out_error) {
        out_error.clear();

        json::Value root;
        json::ParseError parse_err;
        if (!json::parse(json_text, root, parse_err)) {
            out_error = "JSON parse error at line " + std::to_string(parse_err.line) +
                        ", column " + std::to_string(parse_err.column) + ": " + parse_err.message;
            return false;
        }

        if (!root.is_object()) {
            out_error = "Prefab document root must be a JSON object";
            return false;
        }

        if (const json::Value* bundle = root.find("prefabs"); bundle != nullptr) {
            if (!bundle->is_array()) {
                out_error = "Prefab bundle field \"prefabs\" must be an array";
                return false;
            }
            std::vector<PrefabSpec> parsed;
            parsed.reserve(bundle->size());
            for (usize i = 0; i < bundle->size(); ++i) {
                PrefabSpec spec;
                if (!detail::parse_single_prefab((*bundle)[i], spec, out_error)) {
                    return false;
                }
                parsed.push_back(std::move(spec));
            }
            for (PrefabSpec& spec : parsed) {
                std::string key = spec.name;
                prefabs_.insert_or_assign(std::move(key), std::move(spec));
            }
            return true;
        }

        PrefabSpec spec;
        if (!detail::parse_single_prefab(root, spec, out_error)) {
            return false;
        }
        std::string key = spec.name;
        prefabs_.insert_or_assign(std::move(key), std::move(spec));
        return true;
    }

    bool resolve(std::string_view name,
                 json::Value& out_merged_components,
                 std::vector<std::string>& out_tags,
                 std::string& out_error) const {
        out_error.clear();

        std::vector<std::string_view> visiting;
        json::Value merged = json::Value::make_object();
        std::vector<std::string> tags;

        if (!resolve_recursive(name, visiting, merged, tags, out_error)) {
            return false;
        }

        detail::deduplicate_tags_sorted(tags);
        out_merged_components = std::move(merged);
        out_tags = std::move(tags);
        return true;
    }

    bool instantiate(std::string_view name,
                     const json::Value* instance_overrides,
                     json::Value& out_entity,
                     std::string& out_error) const {
        out_error.clear();

        json::Value merged_components;
        std::vector<std::string> merged_tags;
        if (!resolve(name, merged_components, merged_tags, out_error)) {
            return false;
        }

        json::Value entity = json::Value::make_object();
        entity.set("prefab", json::Value::make_string(std::string(name)));

        if (instance_overrides != nullptr && !instance_overrides->is_null()) {
            if (!instance_overrides->is_object()) {
                out_error = "Instance overrides must be a JSON object";
                return false;
            }

            const json::Value* comp_ov = instance_overrides->find("components");
            const json::Value* tags_ov = instance_overrides->find("tags");
            const bool structured = (comp_ov != nullptr || tags_ov != nullptr);

            if (structured) {
                if (comp_ov != nullptr && !comp_ov->is_null()) {
                    if (!comp_ov->is_object()) {
                        out_error = "Instance override field \"components\" must be an object";
                        return false;
                    }
                    detail::deep_merge(merged_components, *comp_ov);
                }
                if (tags_ov != nullptr && !tags_ov->is_null()) {
                    if (!detail::append_tags_from_json(*tags_ov, merged_tags, out_error, "Instance override \"tags\"")) {
                        return false;
                    }
                    detail::deduplicate_tags_sorted(merged_tags);
                }
                for (usize i = 0; i < instance_overrides->size(); ++i) {
                    const std::string& key = instance_overrides->keys()[i];
                    if (key == "components" || key == "tags" || key == "prefab") {
                        continue;
                    }
                    entity.set(key, (*instance_overrides)[i]);
                }
            } else {
                detail::deep_merge(merged_components, *instance_overrides);
            }
        }

        entity.set("components", std::move(merged_components));

        json::Value tags_array = json::Value::make_array();
        for (const std::string& tag : merged_tags) {
            tags_array.push_back(json::Value::make_string(tag));
        }
        entity.set("tags", std::move(tags_array));

        out_entity = std::move(entity);
        return true;
    }

    std::vector<std::string> list_names() const {
        std::vector<std::string> names;
        names.reserve(prefabs_.size());
        for (const auto& [name, _] : prefabs_) {
            names.push_back(name);
        }
        return names;
    }

    bool has(std::string_view name) const noexcept {
        return prefabs_.find(name) != prefabs_.end();
    }

private:
    bool resolve_recursive(std::string_view name,
                           std::vector<std::string_view>& visiting,
                           json::Value& out_components,
                           std::vector<std::string>& out_tags,
                           std::string& out_error) const {
        const auto it = prefabs_.find(name);
        if (it == prefabs_.end()) {
            if (visiting.empty()) {
                out_error = "Prefab not found: " + std::string(name);
            } else {
                out_error = "Missing base prefab \"" + std::string(name) + "\" referenced by \"" +
                            std::string(visiting.back()) + "\"";
            }
            return false;
        }

        for (const std::string_view active : visiting) {
            if (active == it->first) {
                std::string chain;
                for (const std::string_view node : visiting) {
                    if (!chain.empty()) {
                        chain += " -> ";
                    }
                    chain += node;
                }
                chain += " -> ";
                chain += it->first;
                out_error = "Prefab inheritance cycle detected: " + chain;
                return false;
            }
        }

        if (visiting.size() >= kMaxInheritanceDepth) {
            out_error = "Prefab inheritance depth limit exceeded while resolving \"" + it->first + "\"";
            return false;
        }

        const PrefabSpec& spec = it->second;
        visiting.push_back(it->first);

        if (!spec.base.empty()) {
            if (!resolve_recursive(spec.base, visiting, out_components, out_tags, out_error)) {
                visiting.pop_back();
                return false;
            }
        }

        visiting.pop_back();

        if (spec.components.is_object()) {
            detail::deep_merge(out_components, spec.components);
        }
        for (const std::string& tag : spec.tags) {
            out_tags.push_back(tag);
        }
        return true;
    }

    std::map<std::string, PrefabSpec, std::less<>> prefabs_;
};

}  // namespace geai::prefab
