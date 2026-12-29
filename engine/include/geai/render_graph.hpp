#pragma once

#include "geai/types.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <vector>

namespace geai::rg {

struct ResourceId {
    u32 index = 0u;

    bool valid() const noexcept { return index != 0u; }
    bool operator==(const ResourceId&) const noexcept = default;
};

enum class ResourceKind : u8 {
    Texture2D,
    DepthBuffer,
    Buffer,
    Backbuffer,
};

struct ResourceDesc {
    std::string name;
    ResourceKind kind = ResourceKind::Texture2D;
    u32 width = 0u;
    u32 height = 0u;
    u32 bytes = 0u;
    bool external = false;
    u32 format = 0u;
};

struct PassNode {
    std::string name;
    std::vector<ResourceId> reads;
    std::vector<ResourceId> writes;
    bool side_effect = false;
    std::function<void()> execute;
};

struct CompiledGraph {
    static constexpr u32 kNoAliasGroup = std::numeric_limits<u32>::max();

    bool ok = false;
    std::string error;
    std::vector<u32> execution_order;
    std::vector<u32> culled_passes;
    std::vector<u32> physical_alias_group;
    u64 logical_bytes = 0u;
    u64 aliased_bytes = 0u;
};

class RenderGraph {
public:
    ResourceId create_resource(const ResourceDesc& desc) {
        resources_.push_back(desc);
        return ResourceId{static_cast<u32>(resources_.size())};
    }

    u32 add_pass(PassNode pass) {
        const u32 idx = static_cast<u32>(passes_.size());
        passes_.push_back(std::move(pass));
        return idx;
    }

    u32 resource_count() const noexcept { return static_cast<u32>(resources_.size()); }
    u32 pass_count() const noexcept { return static_cast<u32>(passes_.size()); }

    CompiledGraph compile() const {
        CompiledGraph result;
        const u32 num_passes = static_cast<u32>(passes_.size());
        const u32 num_resources = static_cast<u32>(resources_.size());

        result.physical_alias_group.assign(num_resources, CompiledGraph::kNoAliasGroup);

        if (num_passes == 0u) {
            result.ok = true;
            return result;
        }

        // Validate resource handles referenced by passes.
        for (u32 p = 0u; p < num_passes; ++p) {
            for (const ResourceId id : passes_[p].reads) {
                if (!is_valid_resource(id)) {
                    result.ok = false;
                    result.error = "Pass '" + passes_[p].name + "' reads an invalid resource id";
                    return result;
                }
            }
            for (const ResourceId id : passes_[p].writes) {
                if (!is_valid_resource(id)) {
                    result.ok = false;
                    result.error = "Pass '" + passes_[p].name + "' writes an invalid resource id";
                    return result;
                }
            }
        }

        // Record all writers for each resource to distinguish single-writer (SSA)
        // resources from multi-writer mutable resources.
        std::vector<std::vector<u32>> resource_writers(num_resources);
        for (u32 p = 0u; p < num_passes; ++p) {
            for (const ResourceId id : passes_[p].writes) {
                auto& writers = resource_writers[id.index - 1u];
                if (std::find(writers.begin(), writers.end(), p) == writers.end()) {
                    writers.push_back(p);
                }
            }
        }

        // Build dependency DAG. Self-edges on in-place R/W are ignored.
        std::vector<std::vector<u32>> adj(num_passes);
        std::vector<std::vector<u32>> rev_adj(num_passes);
        std::vector<u32> in_degree(num_passes, 0u);

        auto add_edge = [&](u32 from, u32 to) {
            if (from == to) {
                return;
            }
            auto& edges = adj[from];
            if (std::find(edges.begin(), edges.end(), to) == edges.end()) {
                edges.push_back(to);
                rev_adj[to].push_back(from);
                ++in_degree[to];
            }
        };

        // Internal single-writer resources use writer -> reader edges regardless of submission order.
        // External resources may carry temporal feedback across frames, so they use declaration-order
        // RAW/WAR/WAW hazard tracking below to avoid false cycles.
        for (u32 reader = 0u; reader < num_passes; ++reader) {
            for (const ResourceId id : passes_[reader].reads) {
                const u32 r_idx = id.index - 1u;
                if (resource_writers[r_idx].size() == 1u && !resources_[r_idx].external) {
                    add_edge(resource_writers[r_idx][0], reader);
                }
            }
        }

        // Multi-writer and external resources use declaration-order per-resource hazard tracking (RAW, WAW, WAR).
        constexpr u32 kNoWriter = std::numeric_limits<u32>::max();
        std::vector<u32> last_writer(num_resources, kNoWriter);
        std::vector<std::vector<u32>> readers_since_last_writer(num_resources);

        for (u32 p = 0u; p < num_passes; ++p) {
            for (const ResourceId id : passes_[p].reads) {
                const u32 r_idx = id.index - 1u;
                if (resource_writers[r_idx].size() <= 1u && !resources_[r_idx].external) {
                    continue;
                }
                if (last_writer[r_idx] != kNoWriter && last_writer[r_idx] != p) {
                    add_edge(last_writer[r_idx], p);
                }
                auto& readers = readers_since_last_writer[r_idx];
                if (std::find(readers.begin(), readers.end(), p) == readers.end()) {
                    readers.push_back(p);
                }
            }
            for (const ResourceId id : passes_[p].writes) {
                const u32 r_idx = id.index - 1u;
                if (resource_writers[r_idx].size() <= 1u && !resources_[r_idx].external) {
                    continue;
                }
                if (last_writer[r_idx] != kNoWriter && last_writer[r_idx] != p) {
                    add_edge(last_writer[r_idx], p);
                }
                for (const u32 reader : readers_since_last_writer[r_idx]) {
                    if (reader != p) {
                        add_edge(reader, p);
                    }
                }
                last_writer[r_idx] = p;
                readers_since_last_writer[r_idx].clear();
            }
        }

        // Deterministic topological sort (Kahn's algorithm with min-heap tie-breaking).
        std::priority_queue<u32, std::vector<u32>, std::greater<u32>> ready;
        for (u32 p = 0u; p < num_passes; ++p) {
            if (in_degree[p] == 0u) {
                ready.push(p);
            }
        }

        std::vector<u32> full_order;
        full_order.reserve(num_passes);
        while (!ready.empty()) {
            const u32 cur = ready.top();
            ready.pop();
            full_order.push_back(cur);
            for (const u32 next : adj[cur]) {
                if (--in_degree[next] == 0u) {
                    ready.push(next);
                }
            }
        }

        if (full_order.size() != num_passes) {
            result.ok = false;
            result.error = "Dependency cycle detected in render graph";
            return result;
        }

        // Dead-pass culling: backward reachability from Backbuffer/external writes and side_effect passes.
        std::vector<u8> alive(num_passes, 0u);
        std::queue<u32> worklist;
        for (u32 p = 0u; p < num_passes; ++p) {
            bool is_root = passes_[p].side_effect;
            if (!is_root) {
                for (const ResourceId id : passes_[p].writes) {
                    const ResourceDesc& desc = resources_[id.index - 1u];
                    if (desc.kind == ResourceKind::Backbuffer || desc.external) {
                        is_root = true;
                        break;
                    }
                }
            }
            if (is_root && alive[p] == 0u) {
                alive[p] = 1u;
                worklist.push(p);
            }
        }

        while (!worklist.empty()) {
            const u32 cur = worklist.front();
            worklist.pop();
            for (const u32 pred : rev_adj[cur]) {
                if (alive[pred] == 0u) {
                    alive[pred] = 1u;
                    worklist.push(pred);
                }
            }
        }

        // Build final deterministic execution order and culled pass list.
        result.execution_order.reserve(num_passes);
        for (const u32 p : full_order) {
            if (alive[p] != 0u) {
                result.execution_order.push_back(p);
            }
        }
        for (u32 p = 0u; p < num_passes; ++p) {
            if (alive[p] == 0u) {
                result.culled_passes.push_back(p);
            }
        }

        // Compute transient resource lifetime intervals [first_pass, last_pass] in execution order.
        constexpr u32 kUnused = std::numeric_limits<u32>::max();
        std::vector<u32> first_use(num_resources, kUnused);
        std::vector<u32> last_use(num_resources, 0u);

        const u32 exec_count = static_cast<u32>(result.execution_order.size());
        for (u32 step = 0u; step < exec_count; ++step) {
            const PassNode& pass = passes_[result.execution_order[step]];
            for (const ResourceId id : pass.reads) {
                const u32 r = id.index - 1u;
                first_use[r] = std::min(first_use[r], step);
                last_use[r] = std::max(last_use[r], step);
            }
            for (const ResourceId id : pass.writes) {
                const u32 r = id.index - 1u;
                first_use[r] = std::min(first_use[r], step);
                last_use[r] = std::max(last_use[r], step);
            }
        }

        struct LifetimeEntry {
            u32 res_index = 0u;
            u32 first = 0u;
            u32 last = 0u;
            u64 bytes = 0u;
        };

        std::vector<LifetimeEntry> transients;
        transients.reserve(num_resources);
        for (u32 r = 0u; r < num_resources; ++r) {
            if (first_use[r] == kUnused) {
                continue;
            }
            const ResourceDesc& desc = resources_[r];
            if (desc.external || desc.kind == ResourceKind::Backbuffer) {
                continue;
            }
            const u64 sz = compute_resource_bytes(desc);
            transients.push_back(LifetimeEntry{r, first_use[r], last_use[r], sz});
        }

        std::sort(transients.begin(), transients.end(), [](const LifetimeEntry& a, const LifetimeEntry& b) {
            if (a.first != b.first) {
                return a.first < b.first;
            }
            if (a.last != b.last) {
                return a.last < b.last;
            }
            return a.res_index < b.res_index;
        });

        struct PhysicalAliasSlot {
            u32 id = 0u;
            ResourceKind kind = ResourceKind::Texture2D;
            u32 width = 0u;
            u32 height = 0u;
            u32 format = 0u;
            u64 capacity = 0u;
            u32 last_end = 0u;
        };

        std::vector<PhysicalAliasSlot> slots;
        u64 logical_total = 0u;

        for (const LifetimeEntry& entry : transients) {
            logical_total += entry.bytes;
            const ResourceDesc& desc = resources_[entry.res_index];

            // Choose the best reusable slot matching kind, dimensions, and format whose lifetime strictly ended.
            usize best_fit = slots.size();
            usize best_fallback = slots.size();
            for (usize i = 0u; i < slots.size(); ++i) {
                if (slots[i].last_end >= entry.first) {
                    continue;
                }
                if (slots[i].kind != desc.kind ||
                    slots[i].width != desc.width ||
                    slots[i].height != desc.height ||
                    slots[i].format != desc.format) {
                    continue;
                }
                if (slots[i].capacity >= entry.bytes) {
                    if (best_fit == slots.size() || slots[i].capacity < slots[best_fit].capacity) {
                        best_fit = i;
                    }
                } else {
                    if (best_fallback == slots.size() || slots[i].capacity > slots[best_fallback].capacity) {
                        best_fallback = i;
                    }
                }
            }

            const usize chosen = (best_fit != slots.size()) ? best_fit : best_fallback;
            if (chosen != slots.size()) {
                result.physical_alias_group[entry.res_index] = slots[chosen].id;
                slots[chosen].capacity = std::max(slots[chosen].capacity, entry.bytes);
                slots[chosen].last_end = entry.last;
            } else {
                const u32 new_id = static_cast<u32>(slots.size());
                result.physical_alias_group[entry.res_index] = new_id;
                slots.push_back(PhysicalAliasSlot{
                    new_id,
                    desc.kind,
                    desc.width,
                    desc.height,
                    desc.format,
                    entry.bytes,
                    entry.last,
                });
            }
        }

        u64 aliased_total = 0u;
        for (const PhysicalAliasSlot& slot : slots) {
            aliased_total += slot.capacity;
        }

        result.logical_bytes = logical_total;
        result.aliased_bytes = aliased_total;
        result.ok = true;
        return result;
    }

    void execute(const CompiledGraph& compiled) const {
        if (!compiled.ok) {
            return;
        }
        for (const u32 pass_idx : compiled.execution_order) {
            if (pass_idx < passes_.size() && passes_[pass_idx].execute) {
                passes_[pass_idx].execute();
            }
        }
    }

    std::string export_mermaid(const CompiledGraph& compiled) const {
        std::string out;
        out.reserve(512u);
        out += "flowchart LR\n";

        const u32 num_passes = static_cast<u32>(passes_.size());
        const u32 num_resources = static_cast<u32>(resources_.size());

        std::vector<u8> is_culled(num_passes, 0u);
        for (const u32 p : compiled.culled_passes) {
            if (p < num_passes) {
                is_culled[p] = 1u;
            }
        }

        // Emit pass nodes.
        for (u32 p = 0u; p < num_passes; ++p) {
            out += "    p" + std::to_string(p) + "[\"";
            out += sanitize_label(passes_[p].name);
            if (is_culled[p] != 0u) {
                out += " (culled)";
            }
            out += "\"]\n";
        }

        // Emit resource nodes.
        for (u32 r = 0u; r < num_resources; ++r) {
            out += "    r" + std::to_string(r) + "([\"" + sanitize_label(resources_[r].name) + "\"])\n";
        }

        // Emit edges: writers -> resource, resource -> readers.
        for (u32 p = 0u; p < num_passes; ++p) {
            const char* arrow = (is_culled[p] != 0u) ? " -.-> " : " --> ";
            for (const ResourceId id : passes_[p].reads) {
                if (is_valid_resource(id)) {
                    out += "    r" + std::to_string(id.index - 1u) + arrow + "p" + std::to_string(p) + "\n";
                }
            }
            for (const ResourceId id : passes_[p].writes) {
                if (is_valid_resource(id)) {
                    out += "    p" + std::to_string(p) + arrow + "r" + std::to_string(id.index - 1u) + "\n";
                }
            }
        }

        if (!compiled.culled_passes.empty()) {
            out += "    classDef culled stroke-dasharray: 5 5,opacity: 0.6;\n";
            for (const u32 p : compiled.culled_passes) {
                if (p < num_passes) {
                    out += "    class p" + std::to_string(p) + " culled;\n";
                }
            }
        }

        return out;
    }

private:
    bool is_valid_resource(ResourceId id) const noexcept {
        return id.valid() && id.index <= static_cast<u32>(resources_.size());
    }

    static u64 compute_resource_bytes(const ResourceDesc& desc) noexcept {
        if (desc.bytes > 0u) {
            return static_cast<u64>(desc.bytes);
        }
        if (desc.width > 0u && desc.height > 0u) {
            constexpr u64 kDefaultBytesPerPixel = 4u;
            return static_cast<u64>(desc.width) * static_cast<u64>(desc.height) * kDefaultBytesPerPixel;
        }
        return 0u;
    }

    static std::string sanitize_label(const std::string& raw) {
        std::string out;
        out.reserve(raw.size());
        for (const char ch : raw) {
            if (ch == '"') {
                out.push_back('\'');
            } else if (ch == '\r' || ch == '\n') {
                out.push_back(' ');
            } else {
                out.push_back(ch);
            }
        }
        return out;
    }

    std::vector<ResourceDesc> resources_;
    std::vector<PassNode> passes_;
};

}  // namespace geai::rg
