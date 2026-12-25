#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/json.hpp"
#include "geai/picture.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace geai::assets {

// ============================================================================
// Declarative Material Contract (material.json)
// Replaces human node-graph Shader/Material editors for AI agents.
// ============================================================================

struct MaterialDef {
    std::string name = "default_mat";
    f32 albedo[4]{1.0f, 1.0f, 1.0f, 1.0f};
    f32 emissive[3]{0.0f, 0.0f, 0.0f};
    f32 metallic = 0.0f;
    f32 roughness = 0.5f;
    f32 rim_strength = 0.2f;
    f32 uv_scroll[2]{0.0f, 0.0f};
    std::string texture;
    bool additive_blend = false;
    bool double_sided = false;
};

inline bool parse_material_json(std::string_view text, MaterialDef& out, std::string& out_error) {
    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr) || !root.is_object()) {
        out_error = "Invalid material JSON: " + perr.message;
        return false;
    }
    out = MaterialDef{};
    if (const json::Value* n = root.find("name"); n && n->is_string() && !n->as_string().empty()) {
        out.name = n->as_string();
    }
    if (const json::Value* a = root.find("albedo"); a) {
        if (!a->is_array() || (a->size() != 3u && a->size() != 4u)) {
            out_error = "material.albedo must be [r,g,b] or [r,g,b,a]";
            return false;
        }
        for (usize i = 0u; i < a->size(); ++i) {
            out.albedo[i] = std::clamp(static_cast<f32>((*a)[i].as_number(1.0)), 0.0f, 1.0f);
        }
    }
    if (const json::Value* e = root.find("emissive"); e) {
        if (!e->is_array() || e->size() != 3u) {
            out_error = "material.emissive must be [r,g,b]";
            return false;
        }
        for (usize i = 0u; i < 3u; ++i) {
            out.emissive[i] = std::clamp(static_cast<f32>((*e)[i].as_number(0.0)), 0.0f, 10.0f);
        }
    }
    if (const json::Value* m = root.find("metallic"); m && m->is_number()) {
        out.metallic = std::clamp(static_cast<f32>(m->as_number()), 0.0f, 1.0f);
    }
    if (const json::Value* r = root.find("roughness"); r && r->is_number()) {
        out.roughness = std::clamp(static_cast<f32>(r->as_number()), 0.04f, 1.0f);
    }
    if (const json::Value* rim = root.find("rim_strength"); rim && rim->is_number()) {
        out.rim_strength = std::clamp(static_cast<f32>(rim->as_number()), 0.0f, 4.0f);
    }
    if (const json::Value* uv = root.find("uv_scroll"); uv && uv->is_array() && uv->size() == 2u) {
        out.uv_scroll[0] = static_cast<f32>((*uv)[0u].as_number(0.0));
        out.uv_scroll[1] = static_cast<f32>((*uv)[1u].as_number(0.0));
    }
    if (const json::Value* tex = root.find("texture"); tex && tex->is_string()) {
        out.texture = tex->as_string();
    }
    if (const json::Value* bl = root.find("blend"); bl && bl->is_string()) {
        const std::string_view bv = bl->as_string();
        if (bv == "additive") out.additive_blend = true;
        else if (bv == "alpha") out.additive_blend = false;
        else {
            out_error = "Invalid material.blend (expected 'alpha' or 'additive')";
            return false;
        }
    }
    if (const json::Value* ds = root.find("double_sided"); ds && ds->is_bool()) {
        out.double_sided = ds->as_bool();
    }
    return true;
}

// ============================================================================
// Central Asset Manifest Registry & Integrity Validator (assets.manifest.json)
// Replaces human Content Browser / Addressables for AI agents.
// ============================================================================

struct AssetEntry {
    std::string id;
    std::string kind;  // "texture", "mesh", "material", "audio", "level", "shader"
    std::string path;
    u32 max_vertices = 0u;
    u32 max_dim = 0u;
};

struct AssetVerifyReport {
    bool ok = true;
    usize assets_checked = 0u;
    std::vector<std::string> errors;
};

inline bool is_valid_manifest_kind(std::string_view k) noexcept {
    return k == "texture" || k == "mesh" || k == "material" ||
           k == "audio" || k == "level" || k == "shader";
}

inline bool verify_asset_manifest_json(std::string_view manifest_text,
                                       const std::filesystem::path& repo_root,
                                       AssetVerifyReport& rep) {
    rep = AssetVerifyReport{};
    json::Value root;
    json::ParseError perr{};
    if (!json::parse(manifest_text, root, perr) || !root.is_object()) {
        rep.ok = false;
        rep.errors.push_back("Invalid asset manifest JSON: " + perr.message);
        return false;
    }

    const json::Value* list = root.find("assets");
    if (!list || !list->is_array()) {
        rep.ok = false;
        rep.errors.emplace_back("Asset manifest missing 'assets' array");
        return false;
    }

    std::unordered_set<std::string> seen_ids;
    for (usize i = 0u; i < list->size(); ++i) {
        const json::Value& item = (*list)[i];
        if (!item.is_object()) {
            rep.errors.push_back("assets[" + std::to_string(i) + "] must be an object");
            continue;
        }
        const std::string id(item.string_at("id"));
        const std::string kind(item.string_at("kind"));
        const std::string rel_path(item.string_at("path"));

        if (id.empty()) {
            rep.errors.push_back("assets[" + std::to_string(i) + "] missing 'id'");
            continue;
        }
        if (!seen_ids.insert(id).second) {
            rep.errors.push_back("Duplicate asset id: " + id);
            continue;
        }
        if (!is_valid_manifest_kind(kind)) {
            rep.errors.push_back("Asset '" + id + "' has unknown kind: " + kind);
            continue;
        }
        if (rel_path.empty() || rel_path.find("..") != std::string::npos) {
            rep.errors.push_back("Asset '" + id + "' has invalid path: " + rel_path);
            continue;
        }

        const std::filesystem::path full = repo_root / std::filesystem::path(rel_path);
        std::error_code ec;
        if (!std::filesystem::exists(full, ec) || !std::filesystem::is_regular_file(full, ec)) {
            rep.errors.push_back("Asset '" + id + "' file not found: " + rel_path);
            continue;
        }

        const u32 max_verts = item.find("max_vertices")
                                  ? static_cast<u32>(std::max(0.0, item.find("max_vertices")->as_number()))
                                  : 0u;
        const u32 max_dim = item.find("max_dim")
                                ? static_cast<u32>(std::max(0.0, item.find("max_dim")->as_number()))
                                : 0u;

        if (kind == "texture") {
            platform::Picture pic{};
            if (!platform::load_picture(full.string(), pic) || pic.width == 0u || pic.height == 0u) {
                rep.errors.push_back("Asset '" + id + "' failed to decode texture: " + rel_path);
            } else if (max_dim > 0u && (pic.width > max_dim || pic.height > max_dim)) {
                rep.errors.push_back("Asset '" + id + "' exceeds max_dim (" +
                                     std::to_string(pic.width) + "x" + std::to_string(pic.height) + ")");
            }
        } else if (kind == "mesh") {
            std::ifstream f(full, std::ios::binary);
            std::string obj_text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::vector<gpu::MeshVertex3D> verts;
            std::vector<u32> indices;
            std::string oerr;
            if (!gpu::load_obj_mesh(obj_text, 1.0f, 1.0f, 1.0f, verts, indices, oerr)) {
                rep.errors.push_back("Asset '" + id + "' invalid OBJ: " + oerr);
            } else if (max_verts > 0u && verts.size() > max_verts) {
                rep.errors.push_back("Asset '" + id + "' exceeds max_vertices (" +
                                     std::to_string(verts.size()) + " > " + std::to_string(max_verts) + ")");
            }
        } else if (kind == "material") {
            std::ifstream f(full, std::ios::binary);
            std::string mtext((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            MaterialDef mat{};
            std::string merr;
            if (!parse_material_json(mtext, mat, merr)) {
                rep.errors.push_back("Asset '" + id + "' invalid material: " + merr);
            }
        }
        ++rep.assets_checked;
    }

    rep.ok = rep.errors.empty();
    return rep.ok;
}

}  // namespace geai::assets
