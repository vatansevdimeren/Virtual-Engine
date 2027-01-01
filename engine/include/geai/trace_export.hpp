#pragma once

#include "geai/types.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace geai::trace {

// ============================================================================
// Perfetto / Chrome Trace Event Format (JSON) Writer
// ============================================================================
// Zero third-party dependencies. Compatible with ui.perfetto.dev and
// PerfettoSQL trace_processor (including AI trace diagnostics).
// ============================================================================

struct TraceEvent {
    std::string name;
    std::string cat;
    char ph = 'X';
    u64 ts_us = 0u;
    u64 dur_us = 0u;
    u32 pid = 1u;
    u32 tid = 1u;
    std::string counter_name;
    double counter_val = 0.0;
    std::string meta_value;
};

namespace detail {

inline void append_json_escaped(std::string& out, std::string_view text) {
    for (unsigned char c : text) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8]{};
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
}

} // namespace detail

class ChromeTraceWriter {
public:
    static constexpr usize kMaxTraceEvents = 250'000u;

    void reserve(usize count) { events_.reserve(count < kMaxTraceEvents ? count : kMaxTraceEvents); }

    void clear() { events_.clear(); }

    void add_metadata(u32 pid, u32 tid, std::string_view name, std::string_view value) {
        if (events_.size() >= kMaxTraceEvents) return;
        TraceEvent ev;
        ev.name = std::string(name);
        ev.cat = "__metadata";
        ev.ph = 'M';
        ev.pid = pid;
        ev.tid = tid;
        ev.meta_value = std::string(value);
        events_.push_back(std::move(ev));
    }

    void add_complete(std::string_view name,
                      std::string_view cat,
                      u64 ts_us,
                      u64 dur_us,
                      u32 pid = 1u,
                      u32 tid = 1u) {
        if (events_.size() >= kMaxTraceEvents) return;
        TraceEvent ev;
        ev.name = std::string(name);
        ev.cat = std::string(cat);
        ev.ph = 'X';
        ev.ts_us = ts_us;
        ev.dur_us = dur_us;
        ev.pid = pid;
        ev.tid = tid;
        events_.push_back(std::move(ev));
    }

    void add_counter(std::string_view name,
                     std::string_view cat,
                     u64 ts_us,
                     std::string_view arg_key,
                     double val,
                     u32 pid = 1u,
                     u32 tid = 1u) {
        if (events_.size() >= kMaxTraceEvents) return;
        TraceEvent ev;
        ev.name = std::string(name);
        ev.cat = std::string(cat);
        ev.ph = 'C';
        ev.ts_us = ts_us;
        ev.pid = pid;
        ev.tid = tid;
        ev.counter_name = std::string(arg_key);
        ev.counter_val = val;
        events_.push_back(std::move(ev));
    }

    [[nodiscard]] usize event_count() const noexcept { return events_.size(); }

    [[nodiscard]] std::string to_json() const {
        std::string out;
        out.reserve(64u + events_.size() * 128u);
        out += "{\"traceEvents\":[";
        for (usize i = 0u; i < events_.size(); ++i) {
            if (i > 0u) {
                out.push_back(',');
            }
            const TraceEvent& ev = events_[i];
            out += "{\"name\":\"";
            detail::append_json_escaped(out, ev.name);
            out += "\",\"cat\":\"";
            detail::append_json_escaped(out, ev.cat);
            out += "\",\"ph\":\"";
            out.push_back(ev.ph);
            out += "\",\"pid\":";
            out += std::to_string(ev.pid);
            out += ",\"tid\":";
            out += std::to_string(ev.tid);
            if (ev.ph == 'M') {
                out += ",\"args\":{\"name\":\"";
                detail::append_json_escaped(out, ev.meta_value);
                out += "\"}";
            } else if (ev.ph == 'C') {
                out += ",\"ts\":";
                out += std::to_string(ev.ts_us);
                out += ",\"args\":{\"";
                detail::append_json_escaped(out, ev.counter_name);
                out += "\":";
                if (!std::isfinite(ev.counter_val)) {
                    out += '0';
                } else {
                    char num[64]{};
                    if (std::fabs(ev.counter_val) < 1e15) {
                        std::snprintf(num, sizeof(num), "%.4f", ev.counter_val);
                    } else {
                        std::snprintf(num, sizeof(num), "%.17g", ev.counter_val);
                    }
                    out += num;
                }
                out += "}";
            } else {
                out += ",\"ts\":";
                out += std::to_string(ev.ts_us);
                out += ",\"dur\":";
                out += std::to_string(ev.dur_us);
            }
            out.push_back('}');
        }
        out += "],\"displayTimeUnit\":\"ms\"}\n";
        return out;
    }

    bool write_file(const std::string& path, std::string& out_error) const {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) {
            out_error = "Failed to open trace output file: " + path;
            return false;
        }
        const std::string payload = to_json();
        f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        f.flush();
        if (!f.good()) {
            out_error = "Failed to write trace output file: " + path;
            return false;
        }
        return true;
    }

private:
    std::vector<TraceEvent> events_;
};

} // namespace geai::trace
