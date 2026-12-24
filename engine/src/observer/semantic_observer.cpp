#include "geai/observer.hpp"

#include <algorithm>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <system_error>

namespace geai::observer {

namespace {

void append_f32_json(std::string& out, f32 value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    // to_chars, unlike printf, ignores the process locale (which may use ',' as decimal point).
    // FLT_MAX with 2 decimals needs 43 characters including the sign.
    char buf[64];
    const auto res = std::to_chars(
        buf, buf + sizeof(buf), static_cast<double>(value), std::chars_format::fixed, 2);
    const std::string_view text(buf, res.ec == std::errc{} ? static_cast<usize>(res.ptr - buf) : 0u);
    // Values that round to zero print as "0.00", never "-0.00".
    if (text.empty() || text == "-0.00") {
        out += "0.00";
    } else {
        out += text;
    }
}

void append_u64(std::string& out, u64 value) {
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%" PRIu64, value);
    if (n > 0) {
        out.append(buf, static_cast<usize>(n));
    }
}

void append_u32(std::string& out, u32 value) {
    char buf[16];
    const int n = std::snprintf(buf, sizeof(buf), "%u", value);
    if (n > 0) {
        out.append(buf, static_cast<usize>(n));
    }
}

void append_hex64(std::string& out, u64 value) {
    char buf[24];
    const int n = std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, value);
    if (n > 0) {
        out.append(buf, static_cast<usize>(n));
    }
}

void push_record(AnomalyReport& report, const AnomalyRecord& rec, u32 max_records) {
    switch (rec.type) {
        case ANOMALY_NAN_POSITION:
        case ANOMALY_INF_POSITION:
        case ANOMALY_NAN_VELOCITY:
        case ANOMALY_INF_VELOCITY:
            ++report.nan_inf_count;
            break;
        case ANOMALY_OUT_OF_BOUNDS:
            ++report.out_of_bounds_count;
            break;
        case ANOMALY_STUCK:
            ++report.stuck_count;
            break;
        case ANOMALY_NONE:
        default:
            break;
    }
    if (report.records.size() < static_cast<usize>(max_records)) {
        report.records.push_back(rec);
    }
}

void inspect_entity_finite(EntityId id,
                           f32 px,
                           f32 py,
                           f32 vx,
                           f32 vy,
                           u64 tick,
                           const AnomalyConfig& config,
                           AnomalyReport& out_report) {
    if (config.check_nan_inf) {
        if (std::isnan(px) || std::isnan(py)) {
            push_record(out_report,
                        AnomalyRecord{id, ANOMALY_NAN_POSITION, px, py, vx, vy, 0u, tick},
                        config.max_records);
        } else if (std::isinf(px) || std::isinf(py)) {
            push_record(out_report,
                        AnomalyRecord{id, ANOMALY_INF_POSITION, px, py, vx, vy, 0u, tick},
                        config.max_records);
        }

        if (std::isnan(vx) || std::isnan(vy)) {
            push_record(out_report,
                        AnomalyRecord{id, ANOMALY_NAN_VELOCITY, px, py, vx, vy, 0u, tick},
                        config.max_records);
        } else if (std::isinf(vx) || std::isinf(vy)) {
            push_record(out_report,
                        AnomalyRecord{id, ANOMALY_INF_VELOCITY, px, py, vx, vy, 0u, tick},
                        config.max_records);
        }
    }

}

void inspect_world_stateless(const ecs::World& world, const AnomalyConfig& config, AnomalyReport& report) {
    const u64 tick = world.tick();
    const AABB bounds = world.bounds();
    const u32 count = world.entity_count();
    const EntityId* entities = world.dense_entities();
    const auto& tr = world.transforms();
    const auto& vel = world.velocities();

    // Separate passes: a flood of out-of-bounds records must not push out a NaN record.
    for (u32 i = 0; i < count; ++i) {
        inspect_entity_finite(entities[i], tr.pos_x[i], tr.pos_y[i], vel.vel_x[i], vel.vel_y[i],
                              tick, config, report);
    }
    if (!config.check_bounds) {
        return;
    }
    for (u32 i = 0; i < count; ++i) {
        const f32 px = tr.pos_x[i];
        const f32 py = tr.pos_y[i];
        if (config.check_nan_inf && (!std::isfinite(px) || !std::isfinite(py))) {
            continue;  // Already reported as NaN/Inf.
        }
        if (px < bounds.min.x || px > bounds.max.x || py < bounds.min.y || py > bounds.max.y) {
            push_record(report,
                        AnomalyRecord{entities[i], ANOMALY_OUT_OF_BOUNDS, px, py,
                                      vel.vel_x[i], vel.vel_y[i], 0u, tick},
                        config.max_records);
        }
    }
}

}  // namespace

// ============================================================================
// String Helpers
// ============================================================================

const char* anomaly_type_name(AnomalyType type) noexcept {
    switch (type) {
        case ANOMALY_NAN_POSITION:
            return "nan_position";
        case ANOMALY_INF_POSITION:
            return "inf_position";
        case ANOMALY_NAN_VELOCITY:
            return "nan_velocity";
        case ANOMALY_INF_VELOCITY:
            return "inf_velocity";
        case ANOMALY_OUT_OF_BOUNDS:
            return "out_of_bounds";
        case ANOMALY_STUCK:
            return "stuck";
        case ANOMALY_NONE:
        default:
            return "none";
    }
}

const char* entity_tag_name(u32 tag) noexcept {
    switch (tag) {
        case ecs::TAG_PLAYER:
            return "player";
        case ecs::TAG_ENEMY:
            return "enemy";
        case ecs::TAG_WALL:
            return "wall";
        case ecs::TAG_PROJECTILE:
            return "projectile";
        case ecs::TAG_HAZARD:
            return "hazard";
        case ecs::TAG_GOAL:
            return "goal";
        case ecs::TAG_NONE:
        default:
            return "none";
    }
}

// ============================================================================
// AnomalyDetector
// ============================================================================

void AnomalyDetector::reset() noexcept {
    tracked_.clear();
    last_tick_ = 0;
    last_report_.clear();
}

AnomalyReport AnomalyDetector::analyze_stateless(const ecs::World& world,
                                                 const AnomalyConfig& config) {
    AnomalyReport report{};
    if (!world.is_initialized()) {
        return report;
    }

    report.tick = world.tick();
    inspect_world_stateless(world, config, report);
    return report;
}

void AnomalyDetector::reserve(u32 max_entities, u32 max_records) {
    tracked_.reserve(static_cast<usize>(max_entities));
    last_report_.records.reserve(static_cast<usize>(max_records));
}

const AnomalyReport& AnomalyDetector::update(const ecs::World& world, const AnomalyConfig& config) {
    last_report_.clear();
    if (!world.is_initialized()) {
        return last_report_;
    }

    const u64 tick = world.tick();
    last_report_.tick = tick;
    if (tick < last_tick_) {
        tracked_.clear();  // Rewound or cleared world: the history belongs to another timeline.
    }
    last_tick_ = tick;

    inspect_world_stateless(world, config, last_report_);
    if (!config.check_stuck) {
        return last_report_;
    }

    const u32 count = world.entity_count();
    const u32 max_entities = world.max_entities();
    const EntityId* entities = world.dense_entities();
    const auto& tr = world.transforms();
    const auto& vel = world.velocities();
    const auto& col = world.colliders();
    const auto& tags = world.tags();

    if (tracked_.size() < static_cast<usize>(max_entities)) {
        tracked_.resize(static_cast<usize>(max_entities));
    }

    const f32 disp_eps_sq = config.stuck_displacement_epsilon * config.stuck_displacement_epsilon;
    const f32 min_speed_sq = config.stuck_min_speed * config.stuck_min_speed;

    for (u32 i = 0; i < count; ++i) {
        const EntityId id = entities[i];
        const f32 px = tr.pos_x[i];
        const f32 py = tr.pos_y[i];
        const f32 vx = vel.vel_x[i];
        const f32 vy = vel.vel_y[i];

        if (col.is_static[i] != 0u) {
            continue;
        }
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(vx) || !std::isfinite(vy)) {
            continue;
        }

        const u32 slot = id.index();
        if (slot >= tracked_.size()) {
            continue;
        }

        TrackedEntity& entry = tracked_[slot];
        if (entry.initialized == 0u || entry.generation != id.generation()) {
            entry.generation = id.generation();
            entry.anchor_x = px;
            entry.anchor_y = py;
            entry.stuck_ticks = 0u;
            entry.initialized = 1u;
            continue;
        }

        const f32 dx = px - entry.anchor_x;
        const f32 dy = py - entry.anchor_y;
        const f32 disp_sq = dx * dx + dy * dy;
        const f32 speed_sq = vx * vx + vy * vy;

        const bool is_player = (tags.tag[i] == ecs::TAG_PLAYER);
        const bool should_track = is_player || (speed_sq >= min_speed_sq);

        if (should_track && disp_sq <= disp_eps_sq) {
            ++entry.stuck_ticks;
            if (entry.stuck_ticks >= config.stuck_tick_threshold) {
                push_record(last_report_,
                            AnomalyRecord{id, ANOMALY_STUCK, px, py, vx, vy, entry.stuck_ticks, tick},
                            config.max_records);
            }
        } else {
            // Compare against a fixed anchor, not the previous tick: a slow body (or a small dt)
            // moves less than epsilon per tick and would otherwise look stuck.
            entry.anchor_x = px;
            entry.anchor_y = py;
            entry.stuck_ticks = 0u;
        }
    }

    return last_report_;
}

// ============================================================================
// SemanticObserver
// ============================================================================

std::string SemanticObserver::export_json(const ecs::World& world,
                                          const physics::CollisionEventBuffer* collisions,
                                          const AnomalyReport* anomalies,
                                          const ObserverConfig& config) {
    std::string out;
    out.reserve(2048);

    if (!world.is_initialized()) {
        out = "{\"tick\":0,\"state_hash\":\"0x0000000000000000\",\"entity_count\":0,"
              "\"entities\":[],\"collisions\":[],\"anomalies\":[]}";
        return out;
    }

    const u64 tick = world.tick();
    const u64 state_hash = world.compute_state_hash();
    const u32 count = world.entity_count();
    const AABB bounds = world.bounds();
    const EntityId* entities = world.dense_entities();
    const auto& tr = world.transforms();
    const auto& vel = world.velocities();
    const auto& col = world.colliders();
    const auto& tags = world.tags();

    // Compute spatial summary + tag counts + high-level semantic relations
    u32 dynamic_count = 0;
    u32 static_count = 0;
    u32 tag_counts[7] = {0, 0, 0, 0, 0, 0, 0};

    f64 sum_x = 0.0;
    f64 sum_y = 0.0;
    u32 finite_count = 0;
    bool has_occ = false;
    AABB occupied{};

    bool has_player = false;

    for (u32 i = 0; i < count; ++i) {
        if (col.is_static[i] != 0u) {
            ++static_count;
        } else {
            ++dynamic_count;
        }
        const u32 t = tags.tag[i];
        if (t < 7u) {
            ++tag_counts[t];
        } else {
            ++tag_counts[0];
        }

        const f32 px = tr.pos_x[i];
        const f32 py = tr.pos_y[i];
        if (std::isfinite(px) && std::isfinite(py)) {
            sum_x += static_cast<f64>(px);
            sum_y += static_cast<f64>(py);
            ++finite_count;

            const f32 hw = std::isfinite(col.half_w[i]) ? col.half_w[i] : 0.0f;
            const f32 hh = std::isfinite(col.half_h[i]) ? col.half_h[i] : 0.0f;
            const Vec2 mn{px - hw, py - hh};
            const Vec2 mx{px + hw, py + hh};
            if (!has_occ) {
                occupied = AABB{mn, mx};
                has_occ = true;
            } else {
                occupied.expand(mn);
                occupied.expand(mx);
            }

            has_player = has_player || (t == ecs::TAG_PLAYER);
        }
    }

    const f32 centroid_x = (finite_count > 0u) ? static_cast<f32>(sum_x / static_cast<f64>(finite_count)) : 0.0f;
    const f32 centroid_y = (finite_count > 0u) ? static_cast<f32>(sum_y / static_cast<f64>(finite_count)) : 0.0f;

    bool player_near_enemy = false;
    bool player_near_hazard = false;
    bool player_near_goal = false;

    if (has_player) {
        const f32 prox_sq = config.proximity_threshold * config.proximity_threshold;
        const auto extent = [](f32 half) noexcept {
            return (std::isfinite(half) && half > 0.0f) ? half : 0.0f;
        };
        const auto is_near_any_player = [&](u32 target) noexcept {
            for (u32 p = 0; p < count; ++p) {
                if (tags.tag[p] != ecs::TAG_PLAYER) {
                    continue;
                }
                // Gap between the two AABBs. NaN positions fail the final comparison.
                const f32 gap_x = std::fabs(tr.pos_x[target] - tr.pos_x[p]) -
                                  (extent(col.half_w[target]) + extent(col.half_w[p]));
                const f32 gap_y = std::fabs(tr.pos_y[target] - tr.pos_y[p]) -
                                  (extent(col.half_h[target]) + extent(col.half_h[p]));
                const f32 gx = gap_x < 0.0f ? 0.0f : gap_x;
                const f32 gy = gap_y < 0.0f ? 0.0f : gap_y;
                if (gx * gx + gy * gy <= prox_sq) {
                    return true;
                }
            }
            return false;
        };
        for (u32 i = 0; i < count; ++i) {
            const u32 t = tags.tag[i];
            bool* near_flag = nullptr;
            if (t == ecs::TAG_ENEMY) {
                near_flag = &player_near_enemy;
            } else if (t == ecs::TAG_HAZARD) {
                near_flag = &player_near_hazard;
            } else if (t == ecs::TAG_GOAL) {
                near_flag = &player_near_goal;
            }
            if (near_flag != nullptr && !*near_flag) {
                *near_flag = is_near_any_player(i);
            }
        }
    }

    // Header
    out += "{\"tick\":";
    append_u64(out, tick);
    out += ",\"state_hash\":\"";
    append_hex64(out, state_hash);
    out += "\",\"entity_count\":";
    append_u32(out, count);

    out += ",\"bounds\":[";
    append_f32_json(out, bounds.min.x);
    out += ',';
    append_f32_json(out, bounds.min.y);
    out += ',';
    append_f32_json(out, bounds.max.x);
    out += ',';
    append_f32_json(out, bounds.max.y);
    out += ']';

    // Spatial summary
    out += ",\"spatial_summary\":{\"centroid\":[";
    append_f32_json(out, centroid_x);
    out += ',';
    append_f32_json(out, centroid_y);
    out += "],\"occupied_aabb\":[";
    append_f32_json(out, has_occ ? occupied.min.x : 0.0f);
    out += ',';
    append_f32_json(out, has_occ ? occupied.min.y : 0.0f);
    out += ',';
    append_f32_json(out, has_occ ? occupied.max.x : 0.0f);
    out += ',';
    append_f32_json(out, has_occ ? occupied.max.y : 0.0f);
    out += "],\"dynamic_count\":";
    append_u32(out, dynamic_count);
    out += ",\"static_count\":";
    append_u32(out, static_count);

    out += ",\"tag_counts\":{";
    bool first_tag = true;
    for (u32 t = 0; t < 7u; ++t) {
        if (tag_counts[t] == 0u) {
            continue;
        }
        if (!first_tag) {
            out += ',';
        }
        first_tag = false;
        out += '"';
        out += entity_tag_name(t);
        out += "\":";
        append_u32(out, tag_counts[t]);
    }
    out += "},\"relations\":[";
    bool first_rel = true;
    auto push_rel = [&](const char* rel_name) {
        if (!first_rel) {
            out += ',';
        }
        first_rel = false;
        out += '"';
        out += rel_name;
        out += '"';
    };
    if (player_near_enemy) {
        push_rel("player_near_enemy");
    }
    if (player_near_hazard) {
        push_rel("player_near_hazard");
    }
    if (player_near_goal) {
        push_rel("player_near_goal");
    }
    out += "]}";

    // Entities array
    out += ",\"entities\":[";
    const u32 emit_entities = std::min(count, config.max_entities_in_json);
    for (u32 i = 0; i < emit_entities; ++i) {
        if (i > 0u) {
            out += ',';
        }
        out += "{\"id\":";
        append_u64(out, entities[i].raw);
        out += ",\"tag\":\"";
        out += entity_tag_name(tags.tag[i]);
        out += "\",\"static\":";
        out += (col.is_static[i] != 0u) ? "true" : "false";
        out += ",\"pos\":[";
        append_f32_json(out, tr.pos_x[i]);
        out += ',';
        append_f32_json(out, tr.pos_y[i]);
        out += "],\"vel\":[";
        append_f32_json(out, vel.vel_x[i]);
        out += ',';
        append_f32_json(out, vel.vel_y[i]);
        out += "],\"half\":[";
        append_f32_json(out, col.half_w[i]);
        out += ',';
        append_f32_json(out, col.half_h[i]);
        out += "]}";
    }
    out += ']';

    // Collisions array (the total tells consumers when the list is truncated)
    out += ",\"collision_count\":";
    append_u64(out, collisions != nullptr
                        ? static_cast<u64>(collisions->count) + static_cast<u64>(collisions->dropped)
                        : 0ULL);
    out += ",\"collisions\":[";
    if (collisions != nullptr && collisions->events != nullptr) {
        const u32 emit_cols = std::min(collisions->count, config.max_collisions_in_json);
        for (u32 i = 0; i < emit_cols; ++i) {
            const auto& ev = collisions->events[i];
            if (i > 0u) {
                out += ',';
            }
            out += "{\"a\":";
            append_u64(out, ev.entity_a.raw);
            out += ",\"b\":";
            append_u64(out, ev.entity_b.raw);
            out += ",\"pt\":[";
            append_f32_json(out, ev.contact_point.x);
            out += ',';
            append_f32_json(out, ev.contact_point.y);
            out += "],\"n\":[";
            append_f32_json(out, ev.normal.x);
            out += ',';
            append_f32_json(out, ev.normal.y);
            out += "],\"pen\":";
            append_f32_json(out, ev.penetration);
            out += ",\"imp\":";
            append_f32_json(out, ev.impulse);
            out += '}';
        }
    }
    out += ']';

    // Anomalies array, preceded by the totals per kind
    out += ",\"anomaly_counts\":{\"nan_inf\":";
    append_u32(out, anomalies != nullptr ? anomalies->nan_inf_count : 0u);
    out += ",\"out_of_bounds\":";
    append_u32(out, anomalies != nullptr ? anomalies->out_of_bounds_count : 0u);
    out += ",\"stuck\":";
    append_u32(out, anomalies != nullptr ? anomalies->stuck_count : 0u);
    out += "},\"anomalies\":[";
    if (anomalies != nullptr) {
        const usize emit_anom =
            std::min(anomalies->records.size(), static_cast<usize>(config.max_anomalies_in_json));
        for (usize i = 0; i < emit_anom; ++i) {
            const auto& rec = anomalies->records[i];
            if (i > 0u) {
                out += ',';
            }
            out += "{\"id\":";
            append_u64(out, rec.entity.raw);
            out += ",\"type\":\"";
            out += anomaly_type_name(rec.type);
            out += "\",\"tick\":";
            append_u64(out, rec.tick);
            if (rec.type == ANOMALY_STUCK) {
                out += ",\"stuck_ticks\":";
                append_u32(out, rec.stuck_ticks);
            }
            out += '}';
        }
    }
    out += "]}";

    return out;
}

bool SemanticObserver::export_json_to_buffer(const ecs::World& world,
                                             char* out_buffer,
                                             usize buffer_size,
                                             usize* out_written,
                                             const physics::CollisionEventBuffer* collisions,
                                             const AnomalyReport* anomalies,
                                             const ObserverConfig& config) {
    const std::string json = export_json(world, collisions, anomalies, config);
    const usize required = json.size() + 1u;

    if (out_buffer == nullptr || buffer_size < required) {
        if (out_written != nullptr) {
            *out_written = required;
        }
        return false;
    }

    std::memcpy(out_buffer, json.data(), json.size());
    out_buffer[json.size()] = '\0';
    if (out_written != nullptr) {
        *out_written = json.size();
    }
    return true;
}

}  // namespace geai::observer
