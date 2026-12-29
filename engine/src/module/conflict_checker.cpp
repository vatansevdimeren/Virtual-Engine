#include "geai/conflict_checker.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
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

bool is_valid_phase_value(GeaiSystemPhase p) noexcept {
    const i32 v = static_cast<i32>(p);
    return v >= static_cast<i32>(GEAI_PHASE_INPUT) && v <= static_cast<i32>(GEAI_PHASE_UI);
}

bool is_windows_reserved_name(std::string_view lower_seg) noexcept {
    const usize dot = lower_seg.find('.');
    const std::string_view base = (dot == std::string_view::npos) ? lower_seg : lower_seg.substr(0, dot);
    if (base == "con" || base == "prn" || base == "aux" || base == "nul") {
        return true;
    }
    if (base.size() == 4 &&
        (base.compare(0, 3, "com") == 0 || base.compare(0, 3, "lpt") == 0) &&
        base[3] >= '1' && base[3] <= '9') {
        return true;
    }
    return false;
}

bool try_double_to_u64(f64 num, u64& out) noexcept {
    constexpr f64 kU64UpperBound = 18446744073709551616.0;  // 2^64 (exact in IEEE-754 f64)
    if (!std::isfinite(num) || num < 0.0 || num >= kU64UpperBound || std::floor(num) != num) {
        return false;
    }
    out = static_cast<u64>(num);
    return true;
}

bool is_path_within(const std::filesystem::path& child, const std::filesystem::path& parent) {
    auto pit = parent.begin();
    auto cit = child.begin();
    while (pit != parent.end()) {
        if (pit->empty()) {
            ++pit;
            continue;
        }
        if (cit == child.end()) {
            return false;
        }
#if defined(_WIN32)
        if (to_lower_ascii(pit->string()) != to_lower_ascii(cit->string())) {
            return false;
        }
#else
        if (*pit != *cit) {
            return false;
        }
#endif
        ++pit;
        ++cit;
    }
    return true;
}

// Normalizes a relative path by collapsing `.` and `..` segments and converting
// backslashes to forward slashes. Rejects absolute paths (POSIX `/...`, UNC
// `\\...`, Windows drive `C:...`), NTFS ADS colons, control chars, reserved
// Windows device names, trailing dot/space segments, and escaping `..` traversal.
// Returns true on success with `out_normalized` set (lowercased ASCII).
// If the trimmed input is empty, returns true with `out_normalized` empty.
bool normalize_relative_path_ex(std::string_view raw_path,
                                std::string& out_normalized_lower,
                                std::string& out_display_case,
                                std::string& out_reason) {
    out_normalized_lower.clear();
    out_display_case.clear();
    out_reason.clear();

    for (unsigned char ch : raw_path) {
        if (ch < 0x20u) {
            out_reason = "Path contains control or null characters";
            return false;
        }
    }

    const std::string cleaned = trim(raw_path);
    if (cleaned.empty()) {
        return true;
    }

    std::string slash_path;
    slash_path.reserve(cleaned.size());
    for (unsigned char ch : cleaned) {
        if (ch == ':') {
            out_reason = "Colons (drive letters or NTFS alternate data streams) are not permitted";
            return false;
        }
        slash_path.push_back(ch == '\\' ? '/' : static_cast<char>(ch));
    }

    if (slash_path[0] == '/') {
        out_reason = "Absolute or UNC paths are not permitted";
        return false;
    }

    std::vector<std::string> lower_segments;
    std::vector<std::string> display_segments;
    usize pos = 0;
    while (pos < slash_path.size()) {
        const usize next = slash_path.find('/', pos);
        const std::string_view seg =
            (next == std::string::npos)
                ? std::string_view(slash_path).substr(pos)
                : std::string_view(slash_path).substr(pos, next - pos);
        if (!seg.empty() && seg != ".") {
            if (seg == "..") {
                if (lower_segments.empty()) {
                    out_reason = "Path escapes repository root via '..' traversal";
                    return false;
                }
                lower_segments.pop_back();
                display_segments.pop_back();
            } else {
                if (seg.back() == '.' || seg.back() == ' ') {
                    out_reason = "Path segment must not end with '.' or space";
                    return false;
                }
                std::string lower_seg = to_lower_ascii(seg);
                if (is_windows_reserved_name(lower_seg)) {
                    out_reason = "Windows reserved device names are not permitted";
                    return false;
                }
                lower_segments.push_back(std::move(lower_seg));
                display_segments.emplace_back(seg);
            }
        }
        if (next == std::string::npos) {
            break;
        }
        pos = next + 1;
    }

    for (usize i = 0; i < lower_segments.size(); ++i) {
        if (i > 0) {
            out_normalized_lower.push_back('/');
            out_display_case.push_back('/');
        }
        out_normalized_lower += lower_segments[i];
        out_display_case += display_segments[i];
    }
    return true;
}

bool normalize_relative_path(std::string_view raw_path, std::string& out_normalized, std::string& out_reason) {
    std::string display_unused;
    return normalize_relative_path_ex(raw_path, out_normalized, display_unused, out_reason);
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

bool parse_single_component_name_strict(std::string_view text, u64& out_bit) noexcept {
    const std::string lower = to_lower_ascii(trim(text));
    if (lower.empty() || lower == "none" || lower == "geai_comp_none") {
        out_bit = GEAI_COMP_NONE;
        return true;
    }
    for (const auto& e : kComponentBits) {
        if (lower == e.short_name || lower == e.macro_name) {
            out_bit = e.bit;
            return true;
        }
    }
    out_bit = GEAI_COMP_NONE;
    return false;
}

u64 parse_component_mask_strict(const geai::json::Value& value,
                                std::vector<std::string>& out_invalid) {
    if (value.is_number()) {
        const f64 num = value.as_number(-1.0);
        u64 mask = 0ULL;
        if (!try_double_to_u64(num, mask)) {
            out_invalid.push_back(std::to_string(num));
            return 0ULL;
        }
        return mask;
    }
    if (value.is_string()) {
        const auto parts = split_csv(value.as_string().c_str());
        u64 mask = 0ULL;
        for (const auto& p : parts) {
            u64 bit = 0ULL;
            if (parse_single_component_name_strict(p, bit)) {
                mask |= bit;
            } else {
                out_invalid.push_back(p);
            }
        }
        return mask;
    }
    if (value.is_array()) {
        u64 mask = 0ULL;
        for (const auto& item : value.items()) {
            if (item.is_string()) {
                u64 bit = 0ULL;
                const std::string cleaned = trim(item.as_string());
                if (parse_single_component_name_strict(cleaned, bit)) {
                    mask |= bit;
                } else {
                    out_invalid.push_back(cleaned);
                }
            } else if (item.is_number()) {
                const f64 num = item.as_number(-1.0);
                u64 bit = 0ULL;
                if (try_double_to_u64(num, bit)) {
                    mask |= bit;
                } else {
                    out_invalid.push_back(std::to_string(num));
                }
            } else {
                out_invalid.push_back("<non-string-component>");
            }
        }
        return mask;
    }
    out_invalid.push_back("<invalid-component-field>");
    return 0ULL;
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
            const f64 num = phase_val->as_number(-1.0);
            if (!std::isfinite(num) || std::floor(num) != num ||
                num < static_cast<f64>(GEAI_PHASE_INPUT) || num > static_cast<f64>(GEAI_PHASE_UI)) {
                out.has_invalid_phase = true;
                out.invalid_phase_detail = "Manifest '" + out.name + "' has invalid numeric phase " + std::to_string(num);
            } else {
                const i64 p = static_cast<i64>(num);
                out.phase = static_cast<GeaiSystemPhase>(p);
            }
        } else if (phase_val->is_string()) {
            if (!parse_phase(phase_val->as_string(), out.phase)) {
                out.has_invalid_phase = true;
                out.invalid_phase_detail = "Manifest '" + out.name + "' has invalid phase '" + phase_val->as_string() + "'";
            }
        } else {
            out.has_invalid_phase = true;
            out.invalid_phase_detail = "Manifest '" + out.name + "' phase field must be a string or integer in [0..6]";
        }
    }

    if (const auto* rm = obj.find("reads_mask")) {
        out.reads_mask |= parse_component_mask_strict(*rm, out.invalid_components);
    }
    if (const auto* r = obj.find("reads")) {
        out.reads_mask |= parse_component_mask_strict(*r, out.invalid_components);
    }

    if (const auto* wm = obj.find("writes_mask")) {
        out.writes_mask |= parse_component_mask_strict(*wm, out.invalid_components);
    }
    if (const auto* w = obj.find("writes")) {
        out.writes_mask |= parse_component_mask_strict(*w, out.invalid_components);
    }

    if (const auto* after_val = obj.find("after")) {
        auto list = parse_string_list(after_val);
        out.after.insert(out.after.end(), list.begin(), list.end());
    }
    if (const auto* after_sys = obj.find("after_systems")) {
        auto list = parse_string_list(after_sys);
        out.after.insert(out.after.end(), list.begin(), list.end());
    }

    out.owned_files = parse_string_list(obj.find("owned_files"));
    out.events_published = parse_string_list(obj.find("events_published"));
    out.events_subscribed = parse_string_list(obj.find("events_subscribed"));
    return true;
}

bool read_file_text(const std::filesystem::path& path, std::string& out_text) {
    constexpr usize kMaxManifestFileBytes = 32u * 1024u * 1024u;
    out_text.clear();

    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (!ec && fsize > static_cast<std::uintmax_t>(kMaxManifestFileBytes)) {
        return false;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }

    std::string buf;
    if (!ec && fsize > 0) {
        buf.reserve(static_cast<usize>(fsize));
    }
    char chunk[8192];
    while (ifs) {
        ifs.read(chunk, static_cast<std::streamsize>(sizeof(chunk)));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            const usize ugot = static_cast<usize>(got);
            if (ugot > kMaxManifestFileBytes - buf.size()) {
                return false;
            }
            buf.append(chunk, ugot);
        }
    }
    if (ifs.bad()) {
        return false;
    }
    out_text = std::move(buf);
    return true;
}

bool has_invalid_path_hazard(const ConflictReport& report, const std::string& sys_name, const std::string& raw_file) {
    for (const auto& h : report.hazards) {
        if (h.kind == HazardKind::InvalidOwnedFilePath &&
            h.system_a == sys_name &&
            h.detail.find("'" + raw_file + "'") != std::string::npos) {
            return true;
        }
    }
    return false;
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
        case HazardKind::CrossPhaseDependency:   return "CrossPhaseDependency";
        case HazardKind::InvalidPhase:           return "InvalidPhase";
        case HazardKind::InvalidComponent:       return "InvalidComponent";
        case HazardKind::MissingOwnedFile:       return "MissingOwnedFile";
        case HazardKind::InvalidOwnedFilePath:   return "InvalidOwnedFilePath";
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
        u64 mask = 0ULL;
        return try_double_to_u64(num, mask) ? mask : 0ULL;
    }
    if (value.is_string()) {
        const auto parts = split_csv(value.as_string().c_str());
        u64 mask = 0ULL;
        for (const auto& p : parts) {
            u64 bit = 0ULL;
            if (parse_single_component_name_strict(p, bit)) {
                mask |= bit;
            }
        }
        return mask;
    }
    if (value.is_array()) {
        u64 mask = 0ULL;
        for (const auto& item : value.items()) {
            if (item.is_string()) {
                u64 bit = 0ULL;
                if (parse_single_component_name_strict(item.as_string(), bit)) {
                    mask |= bit;
                }
            } else if (item.is_number()) {
                const f64 num = item.as_number(0.0);
                u64 bit = 0ULL;
                if (try_double_to_u64(num, bit)) {
                    mask |= bit;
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

    Value edges_arr = Value::make_array();
    for (const auto& edge : event_edges) {
        Value item = Value::make_object();
        item.set("event", Value::make_string(edge.event_name));
        item.set("publisher", Value::make_string(edge.publisher));
        item.set("subscriber", Value::make_string(edge.subscriber));
        edges_arr.push_back(std::move(item));
    }
    root.set("event_edges", std::move(edges_arr));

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

    // 1b. Validate phase and component specifications recorded during parsing or direct construction.
    for (usize i = 0; i < n; ++i) {
        const AgentSystemSpec& s = *unique_specs[i];
        if (s.has_invalid_phase) {
            report.hazards.push_back(Hazard{
                HazardKind::InvalidPhase,
                s.name,
                s.name,
                s.invalid_phase_detail.empty()
                    ? ("System '" + s.name + "' has invalid phase specification")
                    : s.invalid_phase_detail,
            });
        } else if (!is_valid_phase_value(s.phase)) {
            report.hazards.push_back(Hazard{
                HazardKind::InvalidPhase,
                s.name,
                s.name,
                "System '" + s.name + "' has out-of-range phase value " +
                    std::to_string(static_cast<i32>(s.phase)),
            });
        }

        for (const auto& bad_comp : s.invalid_components) {
            report.hazards.push_back(Hazard{
                HazardKind::InvalidComponent,
                s.name,
                bad_comp,
                "System '" + s.name + "' references unknown component '" + bad_comp + "'",
            });
        }
    }

    // 2. Validate relative owned file paths and detect collisions across different systems.
    std::unordered_map<std::string, usize> file_owner;
    for (usize i = 0; i < n; ++i) {
        for (const auto& raw_file : unique_specs[i]->owned_files) {
            std::string key;
            std::string reason;
            if (!normalize_relative_path(raw_file, key, reason)) {
                report.hazards.push_back(Hazard{
                    HazardKind::InvalidOwnedFilePath,
                    unique_specs[i]->name,
                    raw_file,
                    "System '" + unique_specs[i]->name + "' has invalid owned file path '" +
                        raw_file + "': " + reason,
                });
                continue;
            }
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

    // 3. Build dependency graph (dep -> node), check unknown deps, self-cycles, and cross-phase deps.
    std::vector<std::vector<usize>> adj(n);
    std::vector<usize> indegree(n, 0);
    std::vector<u8> is_self_cycle(n, 0);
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
                if (is_self_cycle[i] == 0) {
                    is_self_cycle[i] = 1;
                    report.hazards.push_back(Hazard{
                        HazardKind::DependencyCycle,
                        unique_specs[i]->name,
                        unique_specs[i]->name,
                        "System '" + unique_specs[i]->name + "' depends on itself",
                    });
                    indegree[i] += 1;
                }
                continue;
            }
            if (static_cast<i32>(unique_specs[i]->phase) < static_cast<i32>(unique_specs[dep_idx]->phase)) {
                report.hazards.push_back(Hazard{
                    HazardKind::CrossPhaseDependency,
                    unique_specs[i]->name,
                    unique_specs[dep_idx]->name,
                    "System '" + unique_specs[i]->name + "' in phase " +
                        std::string(phase_name(unique_specs[i]->phase)) +
                        " cannot depend on '" + unique_specs[dep_idx]->name +
                        "' in later phase " + std::string(phase_name(unique_specs[dep_idx]->phase)),
                });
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
            if (indegree[i] > 0 && is_self_cycle[i] == 0) {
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
        if (!first_a.empty()) {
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

    // 8. Build deterministic publisher -> subscriber event edge summary.
    {
        std::unordered_map<std::string, std::vector<std::string>> publishers_by_event;
        std::unordered_map<std::string, std::vector<std::string>> subscribers_by_event;
        for (usize i = 0; i < n; ++i) {
            const AgentSystemSpec& s = *unique_specs[i];
            for (const auto& ev : s.events_published) {
                if (!ev.empty()) {
                    publishers_by_event[ev].push_back(s.name);
                }
            }
            for (const auto& ev : s.events_subscribed) {
                if (!ev.empty()) {
                    subscribers_by_event[ev].push_back(s.name);
                }
            }
        }
        for (const auto& [ev_name, pubs] : publishers_by_event) {
            auto sub_it = subscribers_by_event.find(ev_name);
            if (sub_it == subscribers_by_event.end()) {
                continue;
            }
            for (const auto& pub_name : pubs) {
                for (const auto& sub_name : sub_it->second) {
                    report.event_edges.push_back(EventEdge{ev_name, pub_name, sub_name});
                }
            }
        }
        std::sort(report.event_edges.begin(), report.event_edges.end(),
                  [](const EventEdge& a, const EventEdge& b) {
                      if (a.event_name != b.event_name) {
                          return a.event_name < b.event_name;
                      }
                      if (a.publisher != b.publisher) {
                          return a.publisher < b.publisher;
                      }
                      return a.subscriber < b.subscriber;
                  });
        report.event_edges.erase(
            std::unique(report.event_edges.begin(), report.event_edges.end(),
                        [](const EventEdge& a, const EventEdge& b) {
                            return a.event_name == b.event_name &&
                                   a.publisher == b.publisher &&
                                   a.subscriber == b.subscriber;
                        }),
            report.event_edges.end());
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
            s.events_published = split_csv(m.events_published);
            s.events_subscribed = split_csv(m.events_subscribed);
            specs.push_back(std::move(s));
        }
    }
    return analyze_systems(specs);
}

bool verify_owned_files_exist(const std::vector<AgentSystemSpec>& systems,
                              const std::string& repo_root,
                              ConflictReport& report) {
    bool all_ok = true;
    const std::filesystem::path root(repo_root);
    std::error_code root_ec;
    const std::filesystem::path canonical_root = std::filesystem::weakly_canonical(root, root_ec);

    for (const auto& s : systems) {
        for (const auto& raw_file : s.owned_files) {
            std::string normalized;
            std::string display_path;
            std::string reason;
            if (!normalize_relative_path_ex(raw_file, normalized, display_path, reason)) {
                all_ok = false;
                if (!has_invalid_path_hazard(report, s.name, raw_file)) {
                    report.hazards.push_back(Hazard{
                        HazardKind::InvalidOwnedFilePath,
                        s.name,
                        raw_file,
                        "System '" + s.name + "' has invalid owned file path '" +
                            raw_file + "': " + reason,
                    });
                }
                continue;
            }
            if (normalized.empty()) {
                continue;
            }

            std::error_code ec;
            const std::filesystem::path full_path = root / std::filesystem::path(display_path);
            const std::filesystem::path canonical_full = std::filesystem::weakly_canonical(full_path, ec);
            if (root_ec || ec || !is_path_within(canonical_full, canonical_root)) {
                all_ok = false;
                if (!has_invalid_path_hazard(report, s.name, raw_file)) {
                    report.hazards.push_back(Hazard{
                        HazardKind::InvalidOwnedFilePath,
                        s.name,
                        raw_file,
                        "System '" + s.name + "' has owned file path '" + raw_file +
                            "' that escapes repository root '" + repo_root + "'",
                    });
                }
                continue;
            }

            if (!std::filesystem::exists(canonical_full, ec) || ec) {
                all_ok = false;
                report.hazards.push_back(Hazard{
                    HazardKind::MissingOwnedFile,
                    s.name,
                    display_path,
                    "Owned file '" + display_path + "' declared by system '" +
                        s.name + "' does not exist under '" + repo_root + "'",
                });
            }
        }
    }

    report.ok = report.hazards.empty();
    return all_ok;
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
    std::filesystem::recursive_directory_iterator it(
        dir, std::filesystem::directory_options::skip_permission_denied, ec);
    const std::filesystem::recursive_directory_iterator end;
    if (ec) {
        out_error = "Failed iterating manifest directory: " + ec.message();
        return false;
    }
    for (; it != end; it.increment(ec)) {
        if (ec) {
            out_error = "Failed iterating manifest directory: " + ec.message();
            return false;
        }
        std::error_code entry_ec;
        if (!it->is_regular_file(entry_ec) || entry_ec) {
            continue;
        }
        const std::string fname = it->path().filename().string();
        if (fname.size() >= kSuffix.size() &&
            fname.compare(fname.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
            files.push_back(it->path());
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
