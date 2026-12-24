#include "geai/conflict_checker.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace geai::conflict {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim(std::string_view sv) {
    usize start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    usize end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

std::vector<std::string> split_csv(const char* csv) {
    std::vector<std::string> out;
    if (csv == nullptr || csv[0] == '\0') {
        return out;
    }
    std::string_view sv(csv);
    usize pos = 0;
    while (pos <= sv.size()) {
        const usize comma = sv.find(',', pos);
        const std::string_view part =
            (comma == std::string_view::npos) ? sv.substr(pos) : sv.substr(pos, comma - pos);
        std::string cleaned = trim(part);
        if (!cleaned.empty()) {
            out.push_back(std::move(cleaned));
        }
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

std::string normalize_path_key(std::string_view path) {
    std::string out;
    out.reserve(path.size());
    bool prev_slash = false;
    for (unsigned char ch : path) {
        char c = static_cast<char>(std::tolower(ch));
        if (c == '\\') {
            c = '/';
        }
        if (c == '/') {
            if (prev_slash) {
                continue;
            }
            prev_slash = true;
        } else {
            prev_slash = false;
        }
        out.push_back(c);
    }
    while (out.size() >= 2 && out[0] == '.' && out[1] == '/') {
        out.erase(0, 2);
    }
    while (!out.empty() && out.back() == '/') {
        out.pop_back();
    }
    return out;
}

struct ComponentBitEntry {
    u64 bit;
    const char* short_name;
    const char* macro_name;
};

constexpr ComponentBitEntry kComponentBits[] = {
    {GEAI_COMP_TRANSFORM, "transform", "geai_comp_transform"},
    {GEAI_COMP_VELOCITY,  "velocity",  "geai_comp_velocity"},
    {GEAI_COMP_COLLIDER,  "collider",  "geai_comp_collider"},
    {GEAI_COMP_TAG,       "tag",       "geai_comp_tag"},
    {GEAI_COMP_HEALTH,    "health",    "geai_comp_health"},
    {GEAI_COMP_LIGHT,     "light",     "geai_comp_light"},
    {GEAI_COMP_PARTICLES, "particles", "geai_comp_particles"},
    {GEAI_COMP_INVENTORY, "inventory", "geai_comp_inventory"},
    {GEAI_COMP_AI,        "ai",        "geai_comp_ai"},
    {GEAI_COMP_CAMERA,    "camera",    "geai_comp_camera"},
    {GEAI_COMP_AUDIO,     "audio",     "geai_comp_audio"},
    {GEAI_COMP_UI,        "ui",        "geai_comp_ui"},
};

std::string format_mask_names(u64 mask) {
    std::string out;
    u64 matched = 0;
    for (const auto& e : kComponentBits) {
        if ((mask & e.bit) != 0ULL) {
            if (!out.empty()) {
                out += ", ";
            }
            out += e.short_name;
            matched |= e.bit;
        }
    }
    const u64 unknown = mask & ~matched;
    if (unknown != 0ULL) {
        if (!out.empty()) {
            out += ", ";
        }
        std::ostringstream oss;
        oss << "0x" << std::hex << unknown;
        out += oss.str();
    }
    return out.empty() ? "none" : out;
}

u64 parse_single_component_name(std::string_view text) {
    const std::string lower = to_lower_ascii(trim(text));
    if (lower.empty() || lower == "none" || lower == "geai_comp_none") {
        return GEAI_COMP_NONE;
    }
    for (const auto& e : kComponentBits) {
        if (lower == e.short_name || lower == e.macro_name) {
            return e.bit;
        }
    }
    return GEAI_COMP_NONE;
}

std::vector<std::string> parse_string_list(const geai::json::Value* val) {
    std::vector<std::string> out;
    if (val == nullptr) {
        return out;
    }
    if (val->is_string()) {
        return split_csv(val->as_string().c_str());
    }
    if (val->is_array()) {
        out.reserve(val->size());
        for (const auto& item : val->items()) {
            if (item.is_string()) {
                std::string cleaned = trim(item.as_string());
                if (!cleaned.empty()) {
                    out.push_back(std::move(cleaned));
                }
            }
        }
    }
    return out;
}

bool parse_spec_object(const geai::json::Value& obj, AgentSystemSpec& out, std::string& out_error) {
    if (!obj.is_object()) {
        out_error = "Manifest entry must be a JSON object";
        return false;
    }

    const std::string_view name_sv = obj.string_at("name");
    if (name_sv.empty()) {
        out_error = "Manifest entry is missing non-empty 'name' field";
        return false;
    }

    out = AgentSystemSpec{};
    out.name = std::string(name_sv);
    out.owner_agent = std::string(obj.string_at("owner_agent"));

    if (const auto* phase_val = obj.find("phase")) {
        if (phase_val->is_number()) {
            const i64 p = static_cast<i64>(phase_val->as_number(-1.0));
            if (p < static_cast<i64>(GEAI_PHASE_INPUT) || p > static_cast<i64>(GEAI_PHASE_UI)) {
                out_error = "Manifest '" + out.name + "' has invalid numeric phase";
                return false;
            }
            out.phase = static_cast<GeaiSystemPhase>(p);
        } else if (phase_val->is_string()) {
            if (!parse_phase(phase_val->as_string(), out.phase)) {
                out_error = "Manifest '" + out.name + "' has invalid phase '" + phase_val->as_string() + "'";
                return false;
            }
        }
    }

    if (const auto* rm = obj.find("reads_mask")) {
        out.reads_mask = parse_component_mask(*rm);
    } else if (const auto* r = obj.find("reads")) {
        out.reads_mask = parse_component_mask(*r);
    }

    if (const auto* wm = obj.find("writes_mask")) {
        out.writes_mask = parse_component_mask(*wm);
    } else if (const auto* w = obj.find("writes")) {
        out.writes_mask = parse_component_mask(*w);
    }

    if (const auto* after_val = obj.find("after")) {
        out.after = parse_string_list(after_val);
    } else if (const auto* after_sys = obj.find("after_systems")) {
        out.after = parse_string_list(after_sys);
    }

    out.owned_files = parse_string_list(obj.find("owned_files"));
    return true;
}

bool read_file_text(const std::filesystem::path& path, std::string& out_text) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out_text = oss.str();
    return true;
}

}  // namespace

const char* hazard_kind_name(HazardKind kind) noexcept {
    switch (kind) {
        case HazardKind::WriteWrite:             return "WriteWrite";
        case HazardKind::ReadWrite:              return "ReadWrite";
        case HazardKind::DependencyCycle:        return "DependencyCycle";
        case HazardKind::UnknownDependency:      return "UnknownDependency";
        case HazardKind::FileOwnershipCollision: return "FileOwnershipCollision";
        case HazardKind::DuplicateSystem:        return "DuplicateSystem";
    }
    return "Unknown";
}

const char* phase_name(GeaiSystemPhase phase) noexcept {
    switch (phase) {
        case GEAI_PHASE_INPUT:        return "INPUT";
        case GEAI_PHASE_AI:           return "AI";
        case GEAI_PHASE_SIMULATION:   return "SIMULATION";
        case GEAI_PHASE_PHYSICS:      return "PHYSICS";
        case GEAI_PHASE_POST_PHYSICS: return "POST_PHYSICS";
        case GEAI_PHASE_RENDER:       return "RENDER";
        case GEAI_PHASE_UI:           return "UI";
    }
    return "UNKNOWN";
}

bool parse_phase(std::string_view text, GeaiSystemPhase& out_phase) noexcept {
    const std::string lower = to_lower_ascii(trim(text));
    if (lower == "input" || lower == "geai_phase_input") {
        out_phase = GEAI_PHASE_INPUT;
        return true;
    }
    if (lower == "ai" || lower == "geai_phase_ai") {
        out_phase = GEAI_PHASE_AI;
        return true;
    }
    if (lower == "simulation" || lower == "sim" || lower == "geai_phase_simulation") {
        out_phase = GEAI_PHASE_SIMULATION;
        return true;
    }
    if (lower == "physics" || lower == "geai_phase_physics") {
        out_phase = GEAI_PHASE_PHYSICS;
        return true;
    }
    if (lower == "post_physics" || lower == "post-physics" || lower == "geai_phase_post_physics") {
        out_phase = GEAI_PHASE_POST_PHYSICS;
        return true;
    }
    if (lower == "render" || lower == "geai_phase_render") {
        out_phase = GEAI_PHASE_RENDER;
        return true;
    }
    if (lower == "ui" || lower == "geai_phase_ui") {
        out_phase = GEAI_PHASE_UI;
        return true;
    }
    return false;
}

u64 parse_component_mask(const geai::json::Value& value) noexcept {
    if (value.is_number()) {
        const f64 num = value.as_number(0.0);
        if (num < 0.0) {
            return 0ULL;
        }
        return static_cast<u64>(num);
    }
    if (value.is_string()) {
        const auto parts = split_csv(value.as_string().c_str());
        u64 mask = 0ULL;
        for (const auto& p : parts) {
            mask |= parse_single_component_name(p);
        }
        return mask;
    }
    if (value.is_array()) {
        u64 mask = 0ULL;
        for (const auto& item : value.items()) {
            if (item.is_string()) {
                mask |= parse_single_component_name(item.as_string());
            } else if (item.is_number()) {
                const f64 num = item.as_number(0.0);
                if (num >= 0.0) {
                    mask |= static_cast<u64>(num);
                }
            }
        }
        return mask;
    }
    return 0ULL;
}

std::string ConflictReport::to_json() const {
    using geai::json::Value;
    Value root = Value::make_object();
    root.set("ok", Value::make_bool(ok));

    Value order = Value::make_array();
    for (const auto& name : execution_order) {
        order.push_back(Value::make_string(name));
    }
    root.set("execution_order", std::move(order));

    Value hz_arr = Value::make_array();
    for (const auto& h : hazards) {
        Value item = Value::make_object();
        item.set("kind", Value::make_string(hazard_kind_name(h.kind)));
        item.set("system_a", Value::make_string(h.system_a));
        item.set("system_b", Value::make_string(h.system_b));
        item.set("detail", Value::make_string(h.detail));
        hz_arr.push_back(std::move(item));
    }
    root.set("hazards", std::move(hz_arr));

    return geai::json::dump(root, 2);
}

ConflictReport analyze_systems(const std::vector<AgentSystemSpec>& systems) {
    ConflictReport report;

    // 1. Detect duplicate system names & build unique index map.
    std::vector<const AgentSystemSpec*> unique_specs;
    std::unordered_map<std::string, usize> name_to_idx;
    unique_specs.reserve(systems.size());

    for (const auto& s : systems) {
        auto it = name_to_idx.find(s.name);
        if (it != name_to_idx.end()) {
            report.hazards.push_back(Hazard{
                HazardKind::DuplicateSystem,
                s.name,
                s.name,
                "Duplicate system name registered by agent '" + s.owner_agent + "'",
            });
            continue;
        }
        const usize idx = unique_specs.size();
        name_to_idx.emplace(s.name, idx);
        unique_specs.push_back(&s);
    }

    const usize n = unique_specs.size();

    // 2. Detect file ownership collisions across different systems.
    std::unordered_map<std::string, usize> file_owner;
    for (usize i = 0; i < n; ++i) {
        for (const auto& raw_file : unique_specs[i]->owned_files) {
            const std::string key = normalize_path_key(raw_file);
            if (key.empty()) {
                continue;
            }
            auto it = file_owner.find(key);
            if (it == file_owner.end()) {
                file_owner.emplace(key, i);
            } else if (it->second != i) {
                const auto* a = unique_specs[it->second];
                const auto* b = unique_specs[i];
                report.hazards.push_back(Hazard{
                    HazardKind::FileOwnershipCollision,
                    a->name,
                    b->name,
                    "Both '" + a->name + "' (" + a->owner_agent + ") and '" +
                        b->name + "' (" + b->owner_agent + ") claim file '" + key + "'",
                });
            }
        }
    }

    // 3. Build dependency graph (dep -> node) and check unknown dependencies.
    std::vector<std::vector<usize>> adj(n);
    std::vector<usize> indegree(n, 0);
    // reachable[v][u] == 1 means v transitively depends on u.
    std::vector<std::vector<u8>> reachable(n, std::vector<u8>(n, 0));

    for (usize i = 0; i < n; ++i) {
        for (const auto& dep_name : unique_specs[i]->after) {
            auto it = name_to_idx.find(dep_name);
            if (it == name_to_idx.end()) {
                report.hazards.push_back(Hazard{
                    HazardKind::UnknownDependency,
                    unique_specs[i]->name,
                    dep_name,
                    "System '" + unique_specs[i]->name + "' depends on unknown system '" + dep_name + "'",
                });
                continue;
            }
            const usize dep_idx = it->second;
            if (dep_idx == i) {
                report.hazards.push_back(Hazard{
                    HazardKind::DependencyCycle,
                    unique_specs[i]->name,
                    unique_specs[i]->name,
                    "System '" + unique_specs[i]->name + "' depends on itself",
                });
                indegree[i] += 1;
                continue;
            }
            if (reachable[i][dep_idx] == 0) {
                reachable[i][dep_idx] = 1;
                adj[dep_idx].push_back(i);
                indegree[i] += 1;
            }
        }
    }

    // 4. Deterministic global topological sort ordered by (phase, name) for cycle detection.
    struct QueueKey {
        i32 phase;
        std::string name;
        usize idx;

        bool operator>(const QueueKey& rhs) const noexcept {
            if (phase != rhs.phase) {
                return phase > rhs.phase;
            }
            return name > rhs.name;
        }
    };

    std::priority_queue<QueueKey, std::vector<QueueKey>, std::greater<QueueKey>> pq;
    for (usize i = 0; i < n; ++i) {
        if (indegree[i] == 0) {
            pq.push(QueueKey{static_cast<i32>(unique_specs[i]->phase), unique_specs[i]->name, i});
        }
    }

    std::vector<usize> topo_order;
    topo_order.reserve(n);
    while (!pq.empty()) {
        const QueueKey cur = pq.top();
        pq.pop();
        topo_order.push_back(cur.idx);
        for (usize next : adj[cur.idx]) {
            if (--indegree[next] == 0) {
                pq.push(QueueKey{static_cast<i32>(unique_specs[next]->phase), unique_specs[next]->name, next});
            }
        }
    }

    if (topo_order.size() < n) {
        std::string cycle_members;
        std::string first_a;
        std::string second_b;
        for (usize i = 0; i < n; ++i) {
            if (indegree[i] > 0) {
                if (first_a.empty()) {
                    first_a = unique_specs[i]->name;
                } else if (second_b.empty()) {
                    second_b = unique_specs[i]->name;
                }
                if (!cycle_members.empty()) {
                    cycle_members += ", ";
                }
                cycle_members += unique_specs[i]->name;
            }
        }
        if (second_b.empty()) {
            second_b = first_a;
        }
        report.hazards.push_back(Hazard{
            HazardKind::DependencyCycle,
            first_a,
            second_b,
            "Dependency cycle detected involving: " + cycle_members,
        });
    }

    // 5. Compute transitive closure for reachability (handles DAGs and cycles safely).
    for (usize k = 0; k < n; ++k) {
        for (usize i = 0; i < n; ++i) {
            if (reachable[i][k] == 0) {
                continue;
            }
            for (usize j = 0; j < n; ++j) {
                if (reachable[k][j] != 0) {
                    reachable[i][j] = 1;
                }
            }
        }
    }

    // 6. Check WriteWrite and ReadWrite hazards between unordered pairs in the same phase.
    for (usize i = 0; i < n; ++i) {
        for (usize j = i + 1; j < n; ++j) {
            const AgentSystemSpec& a = *unique_specs[i];
            const AgentSystemSpec& b = *unique_specs[j];
            if (a.phase != b.phase) {
                continue;
            }
            if (reachable[i][j] != 0 || reachable[j][i] != 0) {
                continue;
            }

            const u64 ww = a.writes_mask & b.writes_mask;
            if (ww != 0ULL) {
                report.hazards.push_back(Hazard{
                    HazardKind::WriteWrite,
                    a.name,
                    b.name,
                    "Concurrent Write-Write hazard in phase " + std::string(phase_name(a.phase)) +
                        " on components: " + format_mask_names(ww),
                });
            }

            const u64 rw_ab = a.writes_mask & b.reads_mask;
            const u64 rw_ba = b.writes_mask & a.reads_mask;
            const u64 rw = rw_ab | rw_ba;
            if (rw != 0ULL) {
                report.hazards.push_back(Hazard{
                    HazardKind::ReadWrite,
                    a.name,
                    b.name,
                    "Unordered Read-Write hazard in phase " + std::string(phase_name(a.phase)) +
                        " on components: " + format_mask_names(rw),
                });
            }
        }
    }

    // 7. Produce deterministic execution_order grouped by phase, respecting topological order.
    report.execution_order.reserve(topo_order.size());
    for (i32 p = static_cast<i32>(GEAI_PHASE_INPUT); p <= static_cast<i32>(GEAI_PHASE_UI); ++p) {
        for (usize idx : topo_order) {
            if (static_cast<i32>(unique_specs[idx]->phase) == p) {
                report.execution_order.push_back(unique_specs[idx]->name);
            }
        }
    }

    report.ok = report.hazards.empty();
    return report;
}

ConflictReport analyze_manifests(const GeaiSystemManifest* manifests, u32 count) {
    std::vector<AgentSystemSpec> specs;
    if (manifests != nullptr && count > 0) {
        specs.reserve(count);
        for (u32 i = 0; i < count; ++i) {
            const GeaiSystemManifest& m = manifests[i];
            AgentSystemSpec s;
            s.name = (m.name != nullptr) ? m.name : "";
            s.owner_agent = (m.owner_agent != nullptr) ? m.owner_agent : "";
            s.phase = m.phase;
            s.reads_mask = m.reads_mask;
            s.writes_mask = m.writes_mask;
            s.after = split_csv(m.after_systems);
            s.owned_files = split_csv(m.owned_files);
            specs.push_back(std::move(s));
        }
    }
    return analyze_systems(specs);
}

bool load_manifest_directory(const std::string& dir_path,
                             std::vector<AgentSystemSpec>& out_systems,
                             std::string& out_error) {
    out_error.clear();
    out_systems.clear();

    std::error_code ec;
    const std::filesystem::path dir(dir_path);
    if (!std::filesystem::exists(dir, ec) || ec) {
        out_error = "Manifest directory not found: " + dir_path;
        return false;
    }
    if (!std::filesystem::is_directory(dir, ec) || ec) {
        out_error = "Path is not a directory: " + dir_path;
        return false;
    }

    std::vector<std::filesystem::path> files;
    constexpr std::string_view kSuffix = ".manifest.json";
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            out_error = "Failed iterating manifest directory: " + ec.message();
            return false;
        }
        if (!entry.is_regular_file(ec) || ec) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() >= kSuffix.size() &&
            fname.compare(fname.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    for (const auto& file_path : files) {
        std::string text;
        if (!read_file_text(file_path, text)) {
            out_error = "Failed to read manifest file: " + file_path.string();
            return false;
        }

        geai::json::Value doc;
        geai::json::ParseError perr;
        if (!geai::json::parse(text, doc, perr)) {
            out_error = "JSON parse error in '" + file_path.string() + "' at line " +
                        std::to_string(perr.line) + ": " + perr.message;
            return false;
        }

        if (doc.is_array()) {
            for (const auto& item : doc.items()) {
                AgentSystemSpec spec;
                std::string serr;
                if (!parse_spec_object(item, spec, serr)) {
                    out_error = file_path.string() + ": " + serr;
                    return false;
                }
                out_systems.push_back(std::move(spec));
            }
        } else if (doc.is_object()) {
            if (const auto* arr = doc.find("systems"); arr != nullptr && arr->is_array()) {
                for (const auto& item : arr->items()) {
                    AgentSystemSpec spec;
                    std::string serr;
                    if (!parse_spec_object(item, spec, serr)) {
                        out_error = file_path.string() + ": " + serr;
                        return false;
                    }
                    out_systems.push_back(std::move(spec));
                }
            } else {
                AgentSystemSpec spec;
                std::string serr;
                if (!parse_spec_object(doc, spec, serr)) {
                    out_error = file_path.string() + ": " + serr;
                    return false;
                }
                out_systems.push_back(std::move(spec));
            }
        } else {
            out_error = file_path.string() + ": Manifest root must be a JSON object or array";
            return false;
        }
    }

    return true;
}

}  // namespace geai::conflict
