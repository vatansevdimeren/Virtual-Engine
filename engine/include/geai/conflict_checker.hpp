#pragma once

#include "geai/json.hpp"
#include "geai/module_api.h"
#include "geai/types.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace geai::conflict {

// ============================================================================
// Multi-Agent Conflict & Ownership Checker
// ============================================================================

struct AgentSystemSpec {
    std::string name;
    std::string owner_agent;
    GeaiSystemPhase phase = GEAI_PHASE_SIMULATION;
    u64 reads_mask = 0;
    u64 writes_mask = 0;
    std::vector<std::string> after;
    std::vector<std::string> owned_files;
};

enum class HazardKind : u8 {
    WriteWrite,
    ReadWrite,
    DependencyCycle,
    UnknownDependency,
    FileOwnershipCollision,
    DuplicateSystem
};

const char* hazard_kind_name(HazardKind kind) noexcept;
const char* phase_name(GeaiSystemPhase phase) noexcept;
bool parse_phase(std::string_view text, GeaiSystemPhase& out_phase) noexcept;
u64 parse_component_mask(const geai::json::Value& value) noexcept;

struct Hazard {
    HazardKind kind = HazardKind::WriteWrite;
    std::string system_a;
    std::string system_b;
    std::string detail;
};

struct ConflictReport {
    bool ok = true;
    std::vector<std::string> execution_order;
    std::vector<Hazard> hazards;

    std::string to_json() const;
};

// Analyzes a list of agent system specifications for duplicate names, file
// ownership collisions, unknown dependencies, dependency cycles, and
// unordered WriteWrite / ReadWrite hazards within the same phase.
ConflictReport analyze_systems(const std::vector<AgentSystemSpec>& systems);

// Converts C-ABI manifests and runs analyze_systems().
ConflictReport analyze_manifests(const GeaiSystemManifest* manifests, u32 count);

// Loads all `*.manifest.json` files from `dir_path` using geai::json::parse().
bool load_manifest_directory(const std::string& dir_path,
                             std::vector<AgentSystemSpec>& out_systems,
                             std::string& out_error);

}  // namespace geai::conflict
