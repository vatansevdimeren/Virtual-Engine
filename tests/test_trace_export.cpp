#include "geai/json.hpp"
#include "geai/trace_export.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

static int g_failures = 0;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);    \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

int main() {
    geai::trace::ChromeTraceWriter writer;
    writer.reserve(4u);
    writer.add_metadata(1u, 1u, "thread_name", "Simulation \"Main\"\\Core");
    writer.add_complete("sim_tick", "sim", 100u, 250u, 1u, 1u);
    writer.add_complete("render_frame", "gpu", 350u, 1200u, 1u, 2u);
    writer.add_counter("memory", "perf", 1550u, "live_bytes", 4096.5, 1u, 1u);

    CHECK(writer.event_count() == 4u);

    const std::string json_text = writer.to_json();
    CHECK(!json_text.empty());

    geai::json::Value root;
    geai::json::ParseError err;
    const bool parsed = geai::json::parse(json_text, root, err);
    CHECK(parsed);
    if (parsed) {
        CHECK(root.is_object());
        const auto* events = root.find("traceEvents");
        CHECK(events != nullptr && events->is_array() && events->size() == 4u);
        if (events != nullptr && events->is_array() && events->size() == 4u) {
            const auto& meta = (*events)[0];
            CHECK(meta.string_at("ph") == "M");
            const auto* args = meta.find("args");
            CHECK(args != nullptr && args->string_at("name") == "Simulation \"Main\"\\Core");

            const auto& span = (*events)[1];
            CHECK(span.string_at("name") == "sim_tick");
            CHECK(span.string_at("ph") == "X");
            const auto* ts_v = span.find("ts");
            const auto* dur_v = span.find("dur");
            CHECK(ts_v != nullptr && ts_v->as_number() == 100.0);
            CHECK(dur_v != nullptr && dur_v->as_number() == 250.0);

            const auto& ctr = (*events)[3];
            CHECK(ctr.string_at("ph") == "C");
            const auto* cargs = ctr.find("args");
            const auto* lb = (cargs != nullptr) ? cargs->find("live_bytes") : nullptr;
            CHECK(lb != nullptr && lb->as_number() == 4096.5);
        }
        CHECK(root.string_at("displayTimeUnit") == "ms");
    }

    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "geai_test_trace_export.json";
    std::string write_err;
    CHECK(writer.write_file(tmp_path.string(), write_err));

    std::ifstream in(tmp_path, std::ios::binary);
    CHECK(in.good());
    std::string disk_content((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
    CHECK(disk_content == json_text);

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    // Verify NaN/Inf and extreme finite counters serialize to valid JSON
    geai::trace::ChromeTraceWriter edge_writer;
    edge_writer.add_counter("edge", "perf", 1u, "nan_v", std::numeric_limits<double>::quiet_NaN());
    edge_writer.add_counter("edge", "perf", 2u, "inf_v", std::numeric_limits<double>::infinity());
    edge_writer.add_counter("edge", "perf", 3u, "big_v", 1e80);
    const std::string edge_json = edge_writer.to_json();
    geai::json::Value edge_root;
    geai::json::ParseError edge_err;
    CHECK(geai::json::parse(edge_json, edge_root, edge_err));
    const auto* edge_events = edge_root.find("traceEvents");
    CHECK(edge_events != nullptr && edge_events->is_array() && edge_events->size() == 3u);
    if (edge_events != nullptr && edge_events->is_array() && edge_events->size() == 3u) {
        const auto* a0 = (*edge_events)[0].find("args");
        const auto* a1 = (*edge_events)[1].find("args");
        const auto* a2 = (*edge_events)[2].find("args");
        CHECK(a0 != nullptr && a0->find("nan_v") != nullptr && a0->find("nan_v")->as_number() == 0.0);
        CHECK(a1 != nullptr && a1->find("inf_v") != nullptr && a1->find("inf_v")->as_number() == 0.0);
        CHECK(a2 != nullptr && a2->find("big_v") != nullptr && a2->find("big_v")->as_number() > 1e79);
    }

    // Verify kMaxTraceEvents cap is enforced on reserve() and add_complete()
    geai::trace::ChromeTraceWriter cap_writer;
    cap_writer.reserve(geai::trace::ChromeTraceWriter::kMaxTraceEvents + 100u);
    for (geai::usize i = 0u; i < geai::trace::ChromeTraceWriter::kMaxTraceEvents + 16u; ++i) {
        cap_writer.add_complete("e", "c", i, 1u, 1u, 1u);
    }
    CHECK(cap_writer.event_count() == geai::trace::ChromeTraceWriter::kMaxTraceEvents);

    if (g_failures == 0) {
        std::printf("PASS test_trace_export\n");
        return 0;
    }
    return 1;
}
