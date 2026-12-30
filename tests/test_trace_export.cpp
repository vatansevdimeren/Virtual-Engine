#include "geai/json.hpp"
#include "geai/trace_export.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

    if (g_failures == 0) {
        std::printf("PASS test_trace_export\n");
        return 0;
    }
    return 1;
}
