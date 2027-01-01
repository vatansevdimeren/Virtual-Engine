#pragma once

#include "geai/json.hpp"
#include "geai/navmesh_3d.hpp"
#include "geai/types.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace geai::level3d {

// ============================================================================
// Declarative 3D Level Format (level3d.json), Validator & Atomic RFC 6902 Patch
// ============================================================================
// Pure C++20, zero third-party dependencies, 100% agent-native (zero GUI).
// Validates schema, prefab .glb existence, light/triangle budgets, and
// 3D NavMesh reachability from player spawn -> every objective spawn.
// ============================================================================

inline constexpr u32 kMaxPointLightsBudget = 64u;
inline constexpr u32 kMaxSpotLightsBudget = 16u;
inline constexpr u32 kMaxTrianglesBudget = 250000u;

struct SkyboxSpec {
    bool enabled = true;
    f32 zenith[3] = {0.09f, 0.22f, 0.48f};
    f32 horizon[3] = {0.72f, 0.66f, 0.62f};
    f32 ground[3] = {0.14f, 0.18f, 0.24f};
    f32 sun_color[3] = {1.0f, 0.88f, 0.68f};
    f32 sun_intensity = 2.4f;
};

struct FogSpec {
    bool enabled = true;
    f32 start = 28.0f;
    f32 end = 140.0f;
    f32 color[3] = {0.44f, 0.50f, 0.58f};
};

struct WaterSpec {
    bool enabled = false;
    f32 cx = 0.0f, cy = -1.5f, cz = 0.0f;
    f32 width = 160.0f, depth = 160.0f;
    f32 wave_amp = 0.30f;
    f32 wave_freq = 0.38f;
    f32 shallow[3] = {0.08f, 0.52f, 0.68f};
    f32 deep[3] = {0.02f, 0.14f, 0.28f};
    f32 alpha = 0.90f;
};

struct ShadowSpec {
    bool enabled = true;
    f32 ortho_half_size = 32.0f;
    f32 near_z = 0.5f;
    f32 far_z = 110.0f;
    f32 bias = 0.0028f;
    f32 strength = 0.72f;
};

struct ReverbSpec {
    f32 room_size = 0.55f;
    f32 damping = 0.45f;
    f32 wet_mix = 0.18f;
};

struct Environment3D {
    SkyboxSpec skybox;
    FogSpec fog;
    WaterSpec water;
    f32 sun_dir[3] = {0.50f, 0.65f, -0.57f};
    ShadowSpec shadow_config;
    ReverbSpec reverb;
};

struct GeometryObj {
    std::string id;
    std::string kind = "box"; // "box" | "cylinder" | "sphere" | "ramp"
    f32 pos[3] = {0.0f, 0.0f, 0.0f};
    f32 rot_deg[3] = {0.0f, 0.0f, 0.0f};
    f32 scale[3] = {1.0f, 1.0f, 1.0f};
    f32 color[4] = {0.6f, 0.65f, 0.72f, 1.0f};
    f32 roughness = 0.58f;
    f32 metallic = 0.22f;
    f32 emissive = 0.0f;
    bool collider = true;
    u32 layer = 1u;
    bool cast_shadow = true;
    bool dynamic = false;
    f32 mass = 10.0f;
};

struct PrefabObj {
    std::string id;
    std::string glb_path;
    f32 pos[3] = {0.0f, 0.0f, 0.0f};
    f32 rot_deg[3] = {0.0f, 0.0f, 0.0f};
    f32 scale[3] = {1.0f, 1.0f, 1.0f};
    bool has_collider_box = false;
    f32 collider_box[3] = {1.0f, 1.0f, 1.0f};
};

struct LightObj {
    std::string id;
    std::string kind = "point"; // "point" | "spot"
    f32 pos[3] = {0.0f, 4.0f, 0.0f};
    f32 dir[3] = {0.0f, -1.0f, 0.0f};
    f32 color[3] = {1.0f, 1.0f, 1.0f};
    f32 intensity = 2.0f;
    f32 range = 16.0f;
    f32 inner_cos = 0.90f;
    f32 outer_cos = 0.75f;
};

struct NavZone {
    std::vector<std::array<f32, 3>> verts;
};

struct SpawnObj {
    std::string id;
    std::string tag = "player"; // "player" | "enemy" | "objective" | "pickup"
    f32 pos[3] = {0.0f, 0.0f, 0.0f};
    f32 yaw_deg = 0.0f;
};

struct Level3D {
    std::string name = "untitled_level";
    Environment3D environment;
    std::vector<GeometryObj> geometry;
    std::vector<PrefabObj> prefabs;
    std::vector<LightObj> lights;
    std::vector<NavZone> nav_zones;
    std::vector<SpawnObj> spawns;
};

struct ValidationReport {
    bool ok = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
    u32 geometry_count = 0u;
    u32 prefab_count = 0u;
    u32 light_count = 0u;
    u32 nav_poly_count = 0u;
    u32 spawn_count = 0u;
    u32 estimated_triangles = 0u;
    u32 objectives_total = 0u;
    u32 objectives_reachable = 0u;
    bool navmesh_reachable = true;
};

namespace detail {

inline bool read_f32(const json::Value& v, f32& out) noexcept {
    if (!v.is_number()) return false;
    const f64 d = v.as_number();
    if (!std::isfinite(d)) return false;
    const f32 f = static_cast<f32>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

template <usize N>
inline void read_vec(const json::Value& obj,
                     std::string_view key,
                     f32 (&out)[N],
                     std::vector<std::string>& errs,
                     const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!v->is_array() || v->size() != N) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be array of " + std::to_string(N) + " numbers");
        return;
    }
    for (usize i = 0u; i < N; ++i) {
        if (!read_f32((*v)[i], out[i])) {
            errs.push_back(ctx + ": '" + std::string(key) + "' has non-finite value");
            return;
        }
    }
}

inline void read_opt_f32(const json::Value& obj,
                         std::string_view key,
                         f32& out,
                         std::vector<std::string>& errs,
                         const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!read_f32(*v, out)) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be a finite number");
    }
}

inline void read_opt_bool(const json::Value& obj,
                          std::string_view key,
                          bool& out,
                          std::vector<std::string>& errs,
                          const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!v->is_bool()) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be a boolean");
        return;
    }
    out = v->as_bool();
}

inline bool resolve_existing_file(const std::string& rel_or_abs,
                                  const std::string& base_dir,
                                  std::string& out_resolved) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(rel_or_abs);
    if (p.empty() || p.is_absolute() || p.has_root_name() || p.has_root_directory()) {
        return false;
    }
    const fs::path norm_rel = p.lexically_normal();
    for (const auto& seg : norm_rel) {
        if (seg == "..") {
            return false;
        }
    }
    if (!base_dir.empty()) {
        const fs::path base = fs::path(base_dir).lexically_normal();
        const fs::path cand = (base / norm_rel).lexically_normal();
        if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
            std::error_code can_ec;
            const fs::path can_base = fs::canonical(base, can_ec);
            if (!can_ec) {
                const fs::path can_cand = fs::canonical(cand, can_ec);
                if (!can_ec) {
                    const fs::path rel_back = can_cand.lexically_relative(can_base);
                    if (rel_back.empty()) {
                        return false;
                    }
                    for (const auto& seg : rel_back) {
                        if (seg == "..") {
                            return false;
                        }
                    }
                    out_resolved = can_cand.string();
                    return true;
                }
            }
            out_resolved = cand.string();
            return true;
        }
    }
    if (fs::exists(norm_rel, ec) && fs::is_regular_file(norm_rel, ec)) {
        out_resolved = norm_rel.string();
        return true;
    }
    return false;
}

inline u32 estimate_geom_tris(std::string_view kind) noexcept {
    if (kind == "box") return 12u;
    if (kind == "ramp") return 8u;
    if (kind == "cylinder") return 64u;
    if (kind == "sphere") return 256u;
    return 12u;
}

} // namespace detail

inline bool parse_level_json(std::string_view json_text,
                             Level3D& out_level,
                             std::vector<std::string>& out_errors) {
    out_level = Level3D{};
    out_errors.clear();

    json::Value root;
    json::ParseError perr{};
    if (!json::parse(json_text, root, perr)) {
        out_errors.push_back("JSON parse error at line " + std::to_string(perr.line) +
                             ", col " + std::to_string(perr.column) + ": " + perr.message);
        return false;
    }
    if (!root.is_object()) {
        out_errors.push_back("Level root must be a JSON object");
        return false;
    }

    if (const auto* nv = root.find("name")) {
        if (!nv->is_string() || nv->as_string().empty()) {
            out_errors.push_back("Level 'name' must be a non-empty string");
        } else {
            out_level.name = nv->as_string();
        }
    }

    // environment
    if (const auto* env = root.find("environment")) {
        if (!env->is_object()) {
            out_errors.push_back("'environment' must be an object");
        } else {
            detail::read_vec(*env, "sun_dir", out_level.environment.sun_dir, out_errors, "environment");
            if (const auto* sky = env->find("skybox")) {
                if (!sky->is_object()) {
                    out_errors.push_back("environment: 'skybox' must be an object");
                } else {
                    detail::read_opt_bool(*sky, "enabled", out_level.environment.skybox.enabled, out_errors, "skybox");
                    detail::read_vec(*sky, "zenith", out_level.environment.skybox.zenith, out_errors, "skybox");
                    detail::read_vec(*sky, "horizon", out_level.environment.skybox.horizon, out_errors, "skybox");
                    detail::read_vec(*sky, "ground", out_level.environment.skybox.ground, out_errors, "skybox");
                    detail::read_vec(*sky, "sun_color", out_level.environment.skybox.sun_color, out_errors, "skybox");
                    detail::read_opt_f32(*sky, "sun_intensity", out_level.environment.skybox.sun_intensity, out_errors, "skybox");
                }
            }
            if (const auto* fog = env->find("fog")) {
                if (!fog->is_object()) {
                    out_errors.push_back("environment: 'fog' must be an object");
                } else {
                    detail::read_opt_bool(*fog, "enabled", out_level.environment.fog.enabled, out_errors, "fog");
                    detail::read_opt_f32(*fog, "start", out_level.environment.fog.start, out_errors, "fog");
                    detail::read_opt_f32(*fog, "end", out_level.environment.fog.end, out_errors, "fog");
                    detail::read_vec(*fog, "color", out_level.environment.fog.color, out_errors, "fog");
                }
            }
            if (const auto* wat = env->find("water")) {
                if (!wat->is_object()) {
                    out_errors.push_back("environment: 'water' must be an object");
                } else {
                    detail::read_opt_bool(*wat, "enabled", out_level.environment.water.enabled, out_errors, "water");
                    detail::read_opt_f32(*wat, "cx", out_level.environment.water.cx, out_errors, "water");
                    detail::read_opt_f32(*wat, "cy", out_level.environment.water.cy, out_errors, "water");
                    detail::read_opt_f32(*wat, "cz", out_level.environment.water.cz, out_errors, "water");
                    detail::read_opt_f32(*wat, "width", out_level.environment.water.width, out_errors, "water");
                    detail::read_opt_f32(*wat, "depth", out_level.environment.water.depth, out_errors, "water");
                    detail::read_opt_f32(*wat, "wave_amp", out_level.environment.water.wave_amp, out_errors, "water");
                    detail::read_opt_f32(*wat, "wave_freq", out_level.environment.water.wave_freq, out_errors, "water");
                    detail::read_vec(*wat, "shallow", out_level.environment.water.shallow, out_errors, "water");
                    detail::read_vec(*wat, "deep", out_level.environment.water.deep, out_errors, "water");
                    detail::read_opt_f32(*wat, "alpha", out_level.environment.water.alpha, out_errors, "water");
                }
            }
            if (const auto* sh = env->find("shadow_config")) {
                if (!sh->is_object()) {
                    out_errors.push_back("environment: 'shadow_config' must be an object");
                } else {
                    detail::read_opt_bool(*sh, "enabled", out_level.environment.shadow_config.enabled, out_errors, "shadow_config");
                    detail::read_opt_f32(*sh, "ortho_half_size", out_level.environment.shadow_config.ortho_half_size, out_errors, "shadow_config");
                    detail::read_opt_f32(*sh, "near_z", out_level.environment.shadow_config.near_z, out_errors, "shadow_config");
                    detail::read_opt_f32(*sh, "far_z", out_level.environment.shadow_config.far_z, out_errors, "shadow_config");
                    detail::read_opt_f32(*sh, "bias", out_level.environment.shadow_config.bias, out_errors, "shadow_config");
                    detail::read_opt_f32(*sh, "strength", out_level.environment.shadow_config.strength, out_errors, "shadow_config");
                }
            }
            if (const auto* rev = env->find("reverb")) {
                if (!rev->is_object()) {
                    out_errors.push_back("environment: 'reverb' must be an object");
                } else {
                    detail::read_opt_f32(*rev, "room_size", out_level.environment.reverb.room_size, out_errors, "reverb");
                    detail::read_opt_f32(*rev, "damping", out_level.environment.reverb.damping, out_errors, "reverb");
                    detail::read_opt_f32(*rev, "wet_mix", out_level.environment.reverb.wet_mix, out_errors, "reverb");
                }
            }
        }
    }

    // geometry[]
    if (const auto* arr = root.find("geometry")) {
        if (!arr->is_array()) {
            out_errors.push_back("'geometry' must be an array");
        } else {
            out_level.geometry.reserve(arr->size());
            for (usize i = 0u; i < arr->size(); ++i) {
                const auto& o = (*arr)[i];
                const std::string ctx = "geometry[" + std::to_string(i) + "]";
                if (!o.is_object()) { out_errors.push_back(ctx + " must be an object"); continue; }
                GeometryObj g{};
                g.id = std::string(o.string_at("id"));
                if (g.id.empty()) out_errors.push_back(ctx + ": missing non-empty 'id'");
                if (const auto* kv = o.find("kind")) {
                    if (!kv->is_string()) out_errors.push_back(ctx + ": 'kind' must be string");
                    else g.kind = kv->as_string();
                }
                if (g.kind != "box" && g.kind != "cylinder" && g.kind != "sphere" && g.kind != "ramp") {
                    out_errors.push_back(ctx + ": invalid 'kind' (" + g.kind + ")");
                }
                detail::read_vec(o, "pos", g.pos, out_errors, ctx);
                detail::read_vec(o, "rot_deg", g.rot_deg, out_errors, ctx);
                detail::read_vec(o, "scale", g.scale, out_errors, ctx);
                if (const auto* mat = o.find("material")) {
                    if (!mat->is_object()) {
                        out_errors.push_back(ctx + ": 'material' must be an object");
                    } else {
                        detail::read_vec(*mat, "color", g.color, out_errors, ctx + ".material");
                        detail::read_opt_f32(*mat, "roughness", g.roughness, out_errors, ctx + ".material");
                        detail::read_opt_f32(*mat, "metallic", g.metallic, out_errors, ctx + ".material");
                        detail::read_opt_f32(*mat, "emissive", g.emissive, out_errors, ctx + ".material");
                    }
                }
                if (const auto* col = o.find("collider")) {
                    if (col->is_bool()) {
                        g.collider = col->as_bool();
                    } else if (col->is_object()) {
                        detail::read_opt_bool(*col, "enabled", g.collider, out_errors, ctx + ".collider");
                        if (const auto* lv = col->find("layer")) {
                            if (!lv->is_number() || !std::isfinite(lv->as_number())) {
                                out_errors.push_back(ctx + ".collider: 'layer' must be a finite number");
                            } else {
                                const f64 ld = std::clamp(lv->as_number(), 0.0, 4294967295.0);
                                g.layer = static_cast<u32>(ld);
                            }
                        }
                    } else {
                        out_errors.push_back(ctx + ": 'collider' must be boolean or object");
                    }
                }
                detail::read_opt_bool(o, "cast_shadow", g.cast_shadow, out_errors, ctx);
                if (const auto* dyn = o.find("dynamic")) {
                    if (dyn->is_bool()) {
                        g.dynamic = dyn->as_bool();
                    } else if (dyn->is_object()) {
                        detail::read_opt_bool(*dyn, "enabled", g.dynamic, out_errors, ctx + ".dynamic");
                        detail::read_opt_f32(*dyn, "mass", g.mass, out_errors, ctx + ".dynamic");
                    } else {
                        out_errors.push_back(ctx + ": 'dynamic' must be boolean or object");
                    }
                }
                out_level.geometry.push_back(std::move(g));
            }
        }
    }

    // prefabs[]
    if (const auto* arr = root.find("prefabs")) {
        if (!arr->is_array()) {
            out_errors.push_back("'prefabs' must be an array");
        } else {
            out_level.prefabs.reserve(arr->size());
            for (usize i = 0u; i < arr->size(); ++i) {
                const auto& o = (*arr)[i];
                const std::string ctx = "prefabs[" + std::to_string(i) + "]";
                if (!o.is_object()) { out_errors.push_back(ctx + " must be an object"); continue; }
                PrefabObj p{};
                p.id = std::string(o.string_at("id"));
                p.glb_path = std::string(o.string_at("glb_path"));
                if (p.id.empty()) out_errors.push_back(ctx + ": missing non-empty 'id'");
                if (p.glb_path.empty()) out_errors.push_back(ctx + ": missing non-empty 'glb_path'");
                detail::read_vec(o, "pos", p.pos, out_errors, ctx);
                detail::read_vec(o, "rot_deg", p.rot_deg, out_errors, ctx);
                detail::read_vec(o, "scale", p.scale, out_errors, ctx);
                if (o.find("collider_box") != nullptr) {
                    p.has_collider_box = true;
                    detail::read_vec(o, "collider_box", p.collider_box, out_errors, ctx);
                }
                out_level.prefabs.push_back(std::move(p));
            }
        }
    }

    // lights[]
    if (const auto* arr = root.find("lights")) {
        if (!arr->is_array()) {
            out_errors.push_back("'lights' must be an array");
        } else {
            out_level.lights.reserve(arr->size());
            for (usize i = 0u; i < arr->size(); ++i) {
                const auto& o = (*arr)[i];
                const std::string ctx = "lights[" + std::to_string(i) + "]";
                if (!o.is_object()) { out_errors.push_back(ctx + " must be an object"); continue; }
                LightObj l{};
                l.id = std::string(o.string_at("id"));
                if (l.id.empty()) l.id = "light_" + std::to_string(i);
                if (const auto* kv = o.find("kind")) {
                    if (!kv->is_string()) {
                        out_errors.push_back(ctx + ": 'kind' must be string");
                    } else {
                        l.kind = kv->as_string();
                    }
                }
                if (l.kind != "point" && l.kind != "spot") {
                    out_errors.push_back(ctx + ": invalid 'kind' (" + l.kind + ")");
                }
                detail::read_vec(o, "pos", l.pos, out_errors, ctx);
                detail::read_vec(o, "dir", l.dir, out_errors, ctx);
                detail::read_vec(o, "color", l.color, out_errors, ctx);
                detail::read_opt_f32(o, "intensity", l.intensity, out_errors, ctx);
                detail::read_opt_f32(o, "range", l.range, out_errors, ctx);
                detail::read_opt_f32(o, "inner_cos", l.inner_cos, out_errors, ctx);
                detail::read_opt_f32(o, "outer_cos", l.outer_cos, out_errors, ctx);
                out_level.lights.push_back(std::move(l));
            }
        }
    }

    // nav_zones[]
    if (const auto* arr = root.find("nav_zones")) {
        if (!arr->is_array()) {
            out_errors.push_back("'nav_zones' must be an array");
        } else {
            out_level.nav_zones.reserve(arr->size());
            for (usize i = 0u; i < arr->size(); ++i) {
                const auto& o = (*arr)[i];
                const std::string ctx = "nav_zones[" + std::to_string(i) + "]";
                if (!o.is_object()) { out_errors.push_back(ctx + " must be an object"); continue; }
                const auto* verts = o.find("verts");
                if (verts == nullptr || !verts->is_array() || verts->size() < 3u) {
                    out_errors.push_back(ctx + ": 'verts' must be array with >= 3 [x,y,z] points");
                    continue;
                }
                NavZone nz{};
                nz.verts.reserve(verts->size());
                for (usize k = 0u; k < verts->size(); ++k) {
                    const auto& pt = (*verts)[k];
                    if (!pt.is_array() || pt.size() != 3u) {
                        out_errors.push_back(ctx + ".verts[" + std::to_string(k) + "] must be [x,y,z]");
                        continue;
                    }
                    std::array<f32, 3> xyz{0.0f, 0.0f, 0.0f};
                    if (!detail::read_f32(pt[0], xyz[0]) || !detail::read_f32(pt[1], xyz[1]) ||
                        !detail::read_f32(pt[2], xyz[2])) {
                        out_errors.push_back(ctx + ".verts[" + std::to_string(k) + "] has non-finite value");
                        continue;
                    }
                    nz.verts.push_back(xyz);
                }
                if (nz.verts.size() >= 3u) {
                    out_level.nav_zones.push_back(std::move(nz));
                }
            }
        }
    }

    // spawns[]
    if (const auto* arr = root.find("spawns")) {
        if (!arr->is_array()) {
            out_errors.push_back("'spawns' must be an array");
        } else {
            out_level.spawns.reserve(arr->size());
            for (usize i = 0u; i < arr->size(); ++i) {
                const auto& o = (*arr)[i];
                const std::string ctx = "spawns[" + std::to_string(i) + "]";
                if (!o.is_object()) { out_errors.push_back(ctx + " must be an object"); continue; }
                SpawnObj s{};
                s.id = std::string(o.string_at("id"));
                s.tag = std::string(o.string_at("tag"));
                if (s.id.empty()) out_errors.push_back(ctx + ": missing non-empty 'id'");
                if (s.tag != "player" && s.tag != "enemy" && s.tag != "objective" && s.tag != "pickup") {
                    out_errors.push_back(ctx + ": invalid 'tag' (" + s.tag + ")");
                }
                detail::read_vec(o, "pos", s.pos, out_errors, ctx);
                detail::read_opt_f32(o, "yaw_deg", s.yaw_deg, out_errors, ctx);
                out_level.spawns.push_back(std::move(s));
            }
        }
    }

    return out_errors.empty();
}

inline ValidationReport validate_level(const Level3D& lvl, const std::string& base_dir = {}) {
    ValidationReport rep{};
    rep.geometry_count = static_cast<u32>(lvl.geometry.size());
    rep.prefab_count = static_cast<u32>(lvl.prefabs.size());
    rep.light_count = static_cast<u32>(lvl.lights.size());
    rep.nav_poly_count = static_cast<u32>(lvl.nav_zones.size());
    rep.spawn_count = static_cast<u32>(lvl.spawns.size());

    std::unordered_set<std::string> ids;
    auto check_unique = [&](const std::string& id, const char* group) {
        if (id.empty()) return;
        if (!ids.insert(std::string(group) + ":" + id).second) {
            rep.errors.push_back("Duplicate " + std::string(group) + " id: " + id);
        }
    };

    for (const auto& g : lvl.geometry) {
        check_unique(g.id, "geometry");
        rep.estimated_triangles += detail::estimate_geom_tris(g.kind);
    }

    for (const auto& p : lvl.prefabs) {
        check_unique(p.id, "prefab");
        std::string resolved;
        if (!detail::resolve_existing_file(p.glb_path, base_dir, resolved)) {
            rep.errors.push_back("Missing prefab GLB file '" + p.glb_path + "' (id=" + p.id + ")");
        }
        rep.estimated_triangles += 256u; // conservative estimate when not decoded
    }

    u32 point_lights = 0u;
    u32 spot_lights = 0u;
    for (const auto& l : lvl.lights) {
        check_unique(l.id, "light");
        if (l.kind == "spot") ++spot_lights;
        else ++point_lights;
    }
    if (point_lights > kMaxPointLightsBudget) {
        rep.warnings.push_back("Point light count (" + std::to_string(point_lights) +
                               ") exceeds DX11 budget (" + std::to_string(kMaxPointLightsBudget) + ")");
    }
    if (spot_lights > kMaxSpotLightsBudget) {
        rep.warnings.push_back("Spot light count (" + std::to_string(spot_lights) +
                               ") exceeds DX11 budget (" + std::to_string(kMaxSpotLightsBudget) + ")");
    }
    if (rep.estimated_triangles > kMaxTrianglesBudget) {
        rep.warnings.push_back("Estimated triangle count (" + std::to_string(rep.estimated_triangles) +
                               ") exceeds budget (" + std::to_string(kMaxTrianglesBudget) + ")");
    }

    // Spawn checks & 3D NavMesh reachability (player -> every objective)
    const SpawnObj* player_spawn = nullptr;
    std::vector<const SpawnObj*> objectives;
    for (const auto& s : lvl.spawns) {
        check_unique(s.id, "spawn");
        if (s.tag == "player" && player_spawn == nullptr) player_spawn = &s;
        if (s.tag == "objective") objectives.push_back(&s);
    }
    rep.objectives_total = static_cast<u32>(objectives.size());

    if (!objectives.empty() && player_spawn == nullptr) {
        rep.navmesh_reachable = false;
        rep.errors.push_back("Objectives exist but no 'player' spawn is defined");
    } else if (player_spawn != nullptr && !objectives.empty()) {
        if (lvl.nav_zones.empty()) {
            rep.navmesh_reachable = false;
            rep.errors.push_back("Objectives exist but 'nav_zones' is empty (cannot verify reachability)");
        } else {
            nav3d::NavMesh3D nav;
            for (const auto& nz : lvl.nav_zones) {
                std::vector<nav3d::Vec3> verts;
                verts.reserve(nz.verts.size());
                for (const auto& v : nz.verts) {
                    verts.push_back({v[0], v[1], v[2]});
                }
                nav.add_polygon(std::move(verts));
            }
            nav.build_adjacency(0.2f);

            auto point_on_navmesh = [&](const nav3d::Vec3& pt) noexcept -> bool {
                f32 best_d2 = 1e30f;
                for (const auto& poly : nav.polys()) {
                    const f32 dx = pt.x - poly.center.x;
                    const f32 dy = std::fabs(pt.y - poly.center.y);
                    const f32 dz = pt.z - poly.center.z;
                    if (dy > 2.5f) continue;
                    // Check polygon bounding proximity (with generous tolerance for large quads)
                    f32 max_r2 = 0.0f;
                    for (const auto& v : poly.verts) {
                        const f32 vx = v.x - poly.center.x;
                        const f32 vz = v.z - poly.center.z;
                        const f32 r2 = vx * vx + vz * vz;
                        if (r2 > max_r2) max_r2 = r2;
                    }
                    const f32 d2 = dx * dx + dz * dz;
                    const f32 pad = std::sqrt(max_r2) + 1.5f;
                    if (d2 <= pad * pad && d2 < best_d2) {
                        best_d2 = d2;
                    }
                }
                return best_d2 < 1e29f;
            };

            const nav3d::Vec3 start{player_spawn->pos[0], player_spawn->pos[1], player_spawn->pos[2]};
            const bool start_ok = point_on_navmesh(start);
            if (!start_ok) {
                rep.navmesh_reachable = false;
                rep.errors.push_back("Player spawn '" + player_spawn->id + "' is outside 3D NavMesh bounds");
            }
            for (const SpawnObj* obj : objectives) {
                const nav3d::Vec3 goal{obj->pos[0], obj->pos[1], obj->pos[2]};
                std::vector<nav3d::Vec3> waypoints;
                if (start_ok && point_on_navmesh(goal) && nav.find_path(start, goal, waypoints)) {
                    ++rep.objectives_reachable;
                } else {
                    rep.navmesh_reachable = false;
                    rep.errors.push_back("Objective '" + obj->id +
                                         "' is unreachable from player spawn '" + player_spawn->id +
                                         "' on 3D NavMesh");
                }
            }
        }
    }

    rep.ok = rep.errors.empty();
    return rep;
}

inline bool apply_level_patch_json(std::string_view level_text,
                                   std::string_view patch_text,
                                   const std::string& base_dir,
                                   std::string& out_patched_json,
                                   ValidationReport& out_report) {
    out_patched_json.clear();
    out_report = ValidationReport{};

    json::Value candidate;
    json::ParseError perr{};
    if (!json::parse(level_text, candidate, perr)) {
        out_report.errors.push_back("Level JSON parse error: " + perr.message);
        return false;
    }

    json::Value ops;
    if (!json::parse(patch_text, ops, perr)) {
        out_report.errors.push_back("Patch JSON parse error: " + perr.message);
        return false;
    }

    json::PatchError patch_err{};
    if (!json::apply_patch(candidate, ops, patch_err)) {
        out_report.errors.push_back("RFC 6902 patch failed at " + patch_err.path + ": " + patch_err.message);
        return false;
    }

    const std::string dumped = json::dump(candidate, 2) + "\n";
    Level3D lvl;
    std::vector<std::string> parse_errs;
    if (!parse_level_json(dumped, lvl, parse_errs)) {
        out_report.errors = std::move(parse_errs);
        return false;
    }

    out_report = validate_level(lvl, base_dir);
    if (!out_report.ok) {
        return false;
    }

    out_patched_json = dumped;
    return true;
}

} // namespace geai::level3d
