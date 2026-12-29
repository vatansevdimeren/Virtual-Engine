#include "test_support.hpp"

#include "geai/render_graph.hpp"

#include <string>
#include <vector>

namespace {

using namespace geai::rg;

void test_dag_ordering_and_execution() {
    RenderGraph graph;

    const ResourceId shadow_map = graph.create_resource({
        .name = "ShadowMap",
        .kind = ResourceKind::DepthBuffer,
        .width = 1024u,
        .height = 1024u,
        .bytes = 4u * 1024u * 1024u,
    });
    const ResourceId hdr_color = graph.create_resource({
        .name = "HDRColor",
        .kind = ResourceKind::Texture2D,
        .width = 1280u,
        .height = 720u,
        .bytes = 8u * 1024u * 1024u,
    });
    const ResourceId bloom_tex = graph.create_resource({
        .name = "BloomTex",
        .kind = ResourceKind::Texture2D,
        .width = 640u,
        .height = 360u,
        .bytes = 4u * 1024u * 1024u,
    });
    const ResourceId backbuffer = graph.create_resource({
        .name = "Backbuffer",
        .kind = ResourceKind::Backbuffer,
        .width = 1280u,
        .height = 720u,
        .external = true,
    });

    std::vector<std::string> trace;

    // Add passes in reverse order to prove topological sorting works regardless of submission order.
    const geai::u32 pass_composite = graph.add_pass({
        .name = "Composite",
        .reads = {hdr_color, bloom_tex},
        .writes = {backbuffer},
        .execute = [&]() { trace.push_back("Composite"); },
    });
    const geai::u32 pass_bloom = graph.add_pass({
        .name = "Bloom",
        .reads = {hdr_color},
        .writes = {bloom_tex},
        .execute = [&]() { trace.push_back("Bloom"); },
    });
    const geai::u32 pass_geometry = graph.add_pass({
        .name = "Geometry",
        .reads = {shadow_map},
        .writes = {hdr_color},
        .execute = [&]() { trace.push_back("Geometry"); },
    });
    const geai::u32 pass_shadow = graph.add_pass({
        .name = "Shadow",
        .reads = {},
        .writes = {shadow_map},
        .execute = [&]() { trace.push_back("Shadow"); },
    });

    const CompiledGraph compiled = graph.compile();
    CHECK(compiled.ok);
    CHECK(compiled.error.empty());
    CHECK(compiled.culled_passes.empty());
    CHECK(compiled.execution_order.size() == 4u);
    CHECK(compiled.execution_order[0] == pass_shadow);
    CHECK(compiled.execution_order[1] == pass_geometry);
    CHECK(compiled.execution_order[2] == pass_bloom);
    CHECK(compiled.execution_order[3] == pass_composite);

    graph.execute(compiled);
    CHECK(trace.size() == 4u);
    CHECK(trace[0] == "Shadow");
    CHECK(trace[1] == "Geometry");
    CHECK(trace[2] == "Bloom");
    CHECK(trace[3] == "Composite");
}

void test_dead_pass_culling_and_side_effect() {
    RenderGraph graph;

    const ResourceId scene_color = graph.create_resource({
        .name = "SceneColor",
        .kind = ResourceKind::Texture2D,
        .bytes = 1024u,
    });
    const ResourceId debug_buf = graph.create_resource({
        .name = "UnusedDebugOverlay",
        .kind = ResourceKind::Buffer,
        .bytes = 512u,
    });
    const ResourceId side_effect_buf = graph.create_resource({
        .name = "GpuReadback",
        .kind = ResourceKind::Buffer,
        .bytes = 256u,
    });
    const ResourceId backbuffer = graph.create_resource({
        .name = "Backbuffer",
        .kind = ResourceKind::Backbuffer,
        .external = true,
    });

    bool ran_main = false;
    bool ran_debug = false;
    bool ran_side_effect_producer = false;
    bool ran_side_effect = false;

    const geai::u32 p_main = graph.add_pass({
        .name = "MainPass",
        .reads = {},
        .writes = {scene_color},
        .execute = [&]() { ran_main = true; },
    });
    const geai::u32 p_present = graph.add_pass({
        .name = "Present",
        .reads = {scene_color},
        .writes = {backbuffer},
    });
    const geai::u32 p_debug = graph.add_pass({
        .name = "DebugPass",
        .reads = {scene_color},
        .writes = {debug_buf},
        .side_effect = false,
        .execute = [&]() { ran_debug = true; },
    });
    const geai::u32 p_se_prod = graph.add_pass({
        .name = "ReadbackProducer",
        .reads = {},
        .writes = {side_effect_buf},
        .execute = [&]() { ran_side_effect_producer = true; },
    });
    const geai::u32 p_se = graph.add_pass({
        .name = "ReadbackSink",
        .reads = {side_effect_buf},
        .writes = {},
        .side_effect = true,
        .execute = [&]() { ran_side_effect = true; },
    });

    (void)p_main;
    (void)p_present;
    (void)p_se_prod;
    (void)p_se;

    const CompiledGraph compiled = graph.compile();
    CHECK(compiled.ok);
    CHECK(compiled.culled_passes.size() == 1u);
    CHECK(compiled.culled_passes[0] == p_debug);
    CHECK(compiled.execution_order.size() == 4u);

    graph.execute(compiled);
    CHECK(ran_main);
    CHECK(!ran_debug);
    CHECK(ran_side_effect_producer);
    CHECK(ran_side_effect);

    const std::string mermaid = graph.export_mermaid(compiled);
    CHECK(mermaid.find("flowchart LR") != std::string::npos);
    CHECK(mermaid.find("MainPass") != std::string::npos);
    CHECK(mermaid.find("DebugPass (culled)") != std::string::npos);
    CHECK(mermaid.find("-.->") != std::string::npos);
    CHECK(mermaid.find("-->") != std::string::npos);
    CHECK(mermaid.find("Backbuffer") != std::string::npos);
}

void test_cycle_detection() {
    RenderGraph graph;

    const ResourceId res_a = graph.create_resource({.name = "A", .bytes = 64u});
    const ResourceId res_b = graph.create_resource({.name = "B", .bytes = 64u});
    const ResourceId backbuffer = graph.create_resource({
        .name = "Backbuffer",
        .kind = ResourceKind::Backbuffer,
        .external = true,
    });

    graph.add_pass({
        .name = "PassA",
        .reads = {res_b},
        .writes = {res_a},
    });
    graph.add_pass({
        .name = "PassB",
        .reads = {res_a},
        .writes = {res_b, backbuffer},
    });

    const CompiledGraph compiled = graph.compile();
    CHECK(!compiled.ok);
    CHECK(!compiled.error.empty());
    CHECK(compiled.error.find("cycle") != std::string::npos);
}

void test_transient_resource_aliasing() {
    RenderGraph graph;

    // Chain of passes where transient resources have strictly disjoint lifetimes:
    //   Pass0 writes t0 (4 MB)
    //   Pass1 reads t0, writes t1 (4 MB)
    //   Pass2 reads t1, writes t2 (4 MB)
    //   Pass3 reads t2, writes Backbuffer
    // Since t0 ends at step 1 and t2 starts at step 2, t0 and t2 MUST alias!
    // Logical bytes = 12 MB, aliased bytes = 8 MB (t0+t2 share one 4 MB slot, t1 uses the other).
    const ResourceId t0 = graph.create_resource({.name = "Temp0", .bytes = 4u * 1024u * 1024u});
    const ResourceId t1 = graph.create_resource({.name = "Temp1", .bytes = 4u * 1024u * 1024u});
    const ResourceId t2 = graph.create_resource({.name = "Temp2", .bytes = 4u * 1024u * 1024u});
    const ResourceId bb = graph.create_resource({
        .name = "Backbuffer",
        .kind = ResourceKind::Backbuffer,
        .external = true,
    });

    graph.add_pass({.name = "P0", .reads = {}, .writes = {t0}});
    graph.add_pass({.name = "P1", .reads = {t0}, .writes = {t1}});
    graph.add_pass({.name = "P2", .reads = {t1}, .writes = {t2}});
    graph.add_pass({.name = "P3", .reads = {t2}, .writes = {bb}});

    const CompiledGraph compiled = graph.compile();
    CHECK(compiled.ok);
    CHECK(compiled.physical_alias_group.size() == 4u);
    CHECK(compiled.logical_bytes == 12u * 1024u * 1024u);
    CHECK(compiled.aliased_bytes == 8u * 1024u * 1024u);
    CHECK(compiled.aliased_bytes < compiled.logical_bytes);

    // t0 and t2 reuse the exact same physical slot; t1 gets a different slot; Backbuffer has none.
    CHECK(compiled.physical_alias_group[t0.index - 1u] == compiled.physical_alias_group[t2.index - 1u]);
    CHECK(compiled.physical_alias_group[t0.index - 1u] != compiled.physical_alias_group[t1.index - 1u]);
    CHECK(compiled.physical_alias_group[bb.index - 1u] == CompiledGraph::kNoAliasGroup);
}

void test_empty_and_invalid_resource() {
    RenderGraph empty;
    const CompiledGraph ec = empty.compile();
    CHECK(ec.ok);
    CHECK(ec.execution_order.empty());
    CHECK(ec.culled_passes.empty());
    CHECK(ec.logical_bytes == 0u);
    CHECK(ec.aliased_bytes == 0u);

    RenderGraph bad;
    bad.add_pass({
        .name = "BadPass",
        .reads = {ResourceId{99u}},
        .writes = {},
        .side_effect = true,
    });
    const CompiledGraph bc = bad.compile();
    CHECK(!bc.ok);
    CHECK(!bc.error.empty());
}

void test_multi_writer_rw_and_raw_war_waw() {
    // Case 1: P1 and P2 both R/W the same resource R -> acyclic order P1 -> P2.
    {
        RenderGraph graph;
        const ResourceId res_r = graph.create_resource({.name = "R", .bytes = 1024u});
        const ResourceId bb = graph.create_resource({
            .name = "Backbuffer",
            .kind = ResourceKind::Backbuffer,
            .external = true,
        });

        std::vector<std::string> trace;
        const geai::u32 p1 = graph.add_pass({
            .name = "P1",
            .reads = {res_r},
            .writes = {res_r},
            .execute = [&]() { trace.push_back("P1"); },
        });
        const geai::u32 p2 = graph.add_pass({
            .name = "P2",
            .reads = {res_r},
            .writes = {res_r, bb},
            .execute = [&]() { trace.push_back("P2"); },
        });

        const CompiledGraph compiled = graph.compile();
        CHECK(compiled.ok);
        CHECK(compiled.error.empty());
        CHECK(compiled.execution_order.size() == 2u);
        if (compiled.execution_order.size() == 2u) {
            CHECK(compiled.execution_order[0] == p1);
            CHECK(compiled.execution_order[1] == p2);
        }
        graph.execute(compiled);
        CHECK(trace.size() == 2u);
        if (trace.size() == 2u) {
            CHECK(trace[0] == "P1");
            CHECK(trace[1] == "P2");
        }
    }

    // Case 2: P0 writes R, P1 reads R, P2 writes R -> acyclic order P0 -> P1 -> P2.
    {
        RenderGraph graph;
        const ResourceId res_r = graph.create_resource({.name = "R", .bytes = 1024u});
        const ResourceId bb = graph.create_resource({
            .name = "Backbuffer",
            .kind = ResourceKind::Backbuffer,
            .external = true,
        });

        std::vector<std::string> trace;
        const geai::u32 p0 = graph.add_pass({
            .name = "P0",
            .reads = {},
            .writes = {res_r},
            .execute = [&]() { trace.push_back("P0"); },
        });
        const geai::u32 p1 = graph.add_pass({
            .name = "P1",
            .reads = {res_r},
            .writes = {},
            .execute = [&]() { trace.push_back("P1"); },
        });
        const geai::u32 p2 = graph.add_pass({
            .name = "P2",
            .reads = {},
            .writes = {res_r, bb},
            .execute = [&]() { trace.push_back("P2"); },
        });

        const CompiledGraph compiled = graph.compile();
        CHECK(compiled.ok);
        CHECK(compiled.error.empty());
        CHECK(compiled.execution_order.size() == 3u);
        if (compiled.execution_order.size() == 3u) {
            CHECK(compiled.execution_order[0] == p0);
            CHECK(compiled.execution_order[1] == p1);
            CHECK(compiled.execution_order[2] == p2);
        }
        graph.execute(compiled);
        CHECK(trace.size() == 3u);
        if (trace.size() == 3u) {
            CHECK(trace[0] == "P0");
            CHECK(trace[1] == "P1");
            CHECK(trace[2] == "P2");
        }
    }
}

void test_aliasing_checks_kind_dims_and_format() {
    // Disjoint lifetimes with identical byte size MUST NOT alias if kind, dimensions, or format differ.
    RenderGraph graph;
    const ResourceId tex_a = graph.create_resource({
        .name = "TexA",
        .kind = ResourceKind::Texture2D,
        .width = 64u,
        .height = 64u,
        .bytes = 16384u,
        .format = 1u,
    });
    const ResourceId depth_b = graph.create_resource({
        .name = "DepthB",
        .kind = ResourceKind::DepthBuffer,
        .width = 64u,
        .height = 64u,
        .bytes = 16384u,
        .format = 1u,
    });
    const ResourceId tex_dims = graph.create_resource({
        .name = "TexDims",
        .kind = ResourceKind::Texture2D,
        .width = 128u,
        .height = 32u,
        .bytes = 16384u,
        .format = 1u,
    });
    const ResourceId tex_fmt = graph.create_resource({
        .name = "TexFmt",
        .kind = ResourceKind::Texture2D,
        .width = 64u,
        .height = 64u,
        .bytes = 16384u,
        .format = 2u,
    });
    const ResourceId tex_match = graph.create_resource({
        .name = "TexMatch",
        .kind = ResourceKind::Texture2D,
        .width = 64u,
        .height = 64u,
        .bytes = 16384u,
        .format = 1u,
    });
    const ResourceId bb = graph.create_resource({
        .name = "Backbuffer",
        .kind = ResourceKind::Backbuffer,
        .external = true,
    });

    graph.add_pass({.name = "P0", .reads = {}, .writes = {tex_a}});
    graph.add_pass({.name = "P1", .reads = {tex_a}, .writes = {depth_b}});
    graph.add_pass({.name = "P2", .reads = {depth_b}, .writes = {tex_dims}});
    graph.add_pass({.name = "P3", .reads = {tex_dims}, .writes = {tex_fmt}});
    graph.add_pass({.name = "P4", .reads = {tex_fmt}, .writes = {tex_match}});
    graph.add_pass({.name = "P5", .reads = {tex_match}, .writes = {bb}});

    const CompiledGraph compiled = graph.compile();
    CHECK(compiled.ok);
    const geai::u32 g_a = compiled.physical_alias_group[tex_a.index - 1u];
    const geai::u32 g_d = compiled.physical_alias_group[depth_b.index - 1u];
    const geai::u32 g_dims = compiled.physical_alias_group[tex_dims.index - 1u];
    const geai::u32 g_fmt = compiled.physical_alias_group[tex_fmt.index - 1u];
    const geai::u32 g_match = compiled.physical_alias_group[tex_match.index - 1u];

    CHECK(g_a != g_d);
    CHECK(g_a != g_dims);
    CHECK(g_a != g_fmt);
    CHECK(g_d != g_dims);
    CHECK(g_d != g_fmt);
    CHECK(g_dims != g_fmt);
    CHECK(g_match == g_a);
    CHECK(compiled.logical_bytes == 5u * 16384u);
    CHECK(compiled.aliased_bytes == 4u * 16384u);
}

void test_external_temporal_feedback_no_false_cycle() {
    RenderGraph graph;
    const ResourceId history = graph.create_resource({
        .name = "HistoryBuffer",
        .kind = ResourceKind::Texture2D,
        .width = 1280u,
        .height = 720u,
        .bytes = 1280u * 720u * 4u,
        .external = true,
    });
    const ResourceId hdr = graph.create_resource({
        .name = "HdrColor",
        .kind = ResourceKind::Texture2D,
        .width = 1280u,
        .height = 720u,
        .bytes = 1280u * 720u * 4u,
    });
    const ResourceId bb = graph.create_resource({
        .name = "Backbuffer",
        .kind = ResourceKind::Backbuffer,
        .external = true,
    });

    std::vector<std::string> trace;
    const geai::u32 p_lighting = graph.add_pass({
        .name = "Lighting",
        .reads = {history},
        .writes = {hdr},
        .execute = [&]() { trace.push_back("Lighting"); },
    });
    const geai::u32 p_taa = graph.add_pass({
        .name = "TAA",
        .reads = {hdr, history},
        .writes = {history, bb},
        .execute = [&]() { trace.push_back("TAA"); },
    });

    const CompiledGraph compiled = graph.compile();
    CHECK(compiled.ok);
    CHECK(compiled.error.empty());
    CHECK(compiled.execution_order.size() == 2u);
    if (compiled.execution_order.size() == 2u) {
        CHECK(compiled.execution_order[0] == p_lighting);
        CHECK(compiled.execution_order[1] == p_taa);
    }
    graph.execute(compiled);
    CHECK(trace.size() == 2u);
    if (trace.size() == 2u) {
        CHECK(trace[0] == "Lighting");
        CHECK(trace[1] == "TAA");
    }
}

}  // namespace

int main() {
    test_dag_ordering_and_execution();
    test_dead_pass_culling_and_side_effect();
    test_cycle_detection();
    test_transient_resource_aliasing();
    test_empty_and_invalid_resource();
    test_multi_writer_rw_and_raw_war_waw();
    test_aliasing_checks_kind_dims_and_format();
    test_external_temporal_feedback_no_false_cycle();
    return ::test::finish("test_render_graph");
}
