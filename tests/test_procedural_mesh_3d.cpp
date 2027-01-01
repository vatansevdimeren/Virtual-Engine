#include "geai/gltf.hpp"
#include "geai/procedural_mesh_3d.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);    \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

int main() {
    // 1. All 7 shapes + taper + bevel + mirror_x/z + lathe + children + pivot: bottom
    const char* recipe_json = R"({
      "name": "all_shapes_test",
      "scale": 1.0,
      "pivot": "bottom",
      "materials": [
        { "name": "metal", "base_color": [0.5, 0.55, 0.6, 1.0], "metallic": 0.8, "roughness": 0.35 },
        { "name": "glow",  "base_color": [0.2, 0.9, 1.0, 1.0],  "metallic": 0.1, "roughness": 0.2, "emissive": [0.2, 0.9, 1.0] }
      ],
      "parts": [
        { "shape": "box",      "pos": [0, 0, 0], "scale": [1, 1, 1], "taper": 0.8, "bevel": 0.1, "material": "metal" },
        { "shape": "cylinder", "pos": [2, 0, 0], "segments": 12, "taper": 0.7, "material": "metal" },
        { "shape": "sphere",   "pos": [-2, 0, 0], "segments": 12, "material": "glow" },
        { "shape": "cone",     "pos": [0, 0, 2], "segments": 10, "material": "metal" },
        { "shape": "prism",    "pos": [0, 0, -2], "segments": 6, "taper": 0.9, "material": "metal" },
        { "shape": "torus",    "pos": [2, 1, 2], "segments": 16, "torus_minor": 0.2, "material": "glow" },
        { "shape": "lathe",    "pos": [-2, 1, -2], "segments": 12, "profile": [[0.2,0.0],[0.5,0.4],[0.3,0.9]], "material": "metal",
          "children": [
            { "shape": "box", "pos": [0.6, 0.2, 0.0], "scale": [0.3, 0.3, 0.3], "mirror_x": true, "mirror_z": true, "material": "glow" }
          ]
        }
      ]
    })";

    geai::proc3d::CompiledMesh mesh;
    std::string err;
    CHECK(geai::proc3d::compile_recipe_json(recipe_json, mesh, err));
    CHECK(!mesh.verts.empty());
    CHECK(!mesh.indices.empty());
    CHECK(std::fabs(mesh.bounds_min[1]) < 0.001f); // pivot: bottom aligns min_y to 0

    // 2. GLB export & round-trip verify with gltf.hpp
    std::vector<geai::u8> glb;
    CHECK(geai::proc3d::export_glb_bytes(mesh, glb, err));
    CHECK(glb.size() > 32u);

    geai::gltf::GltfScene scene;
    CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
    CHECK(scene.verts.size() == mesh.verts.size());
    CHECK(scene.indices.size() == mesh.indices.size());
    CHECK(scene.materials.size() == 2u);

    // 3. Pivot center check
    const char* center_json = R"({
      "name": "centered",
      "pivot": "center",
      "parts": [{ "shape": "box", "pos": [5, 10, -3], "scale": [2, 4, 6] }]
    })";
    geai::proc3d::CompiledMesh cm;
    CHECK(geai::proc3d::compile_recipe_json(center_json, cm, err));
    CHECK(std::fabs((cm.bounds_min[0] + cm.bounds_max[0]) * 0.5f) < 0.001f);
    CHECK(std::fabs((cm.bounds_min[1] + cm.bounds_max[1]) * 0.5f) < 0.001f);
    CHECK(std::fabs((cm.bounds_min[2] + cm.bounds_max[2]) * 0.5f) < 0.001f);

    // 4. Reject invalid shape, missing lathe profile, malformed JSON
    geai::proc3d::CompiledMesh bad;
    CHECK(!geai::proc3d::compile_recipe_json(R"({"parts":[{"shape":"invalid_shape"}]})", bad, err));
    CHECK(!geai::proc3d::compile_recipe_json(R"({"parts":[{"shape":"lathe"}]})", bad, err));
    CHECK(!geai::proc3d::compile_recipe_json("{broken json", bad, err));
    CHECK(!geai::proc3d::compile_recipe_json(R"({"parts":[]})", bad, err));

    // 5. Torus outward winding check (DX11 LH CW convention: (p1-p0)x(p2-p0) . avg_n > 0)
    const char* torus_json = R"({
      "name": "torus_winding",
      "parts": [{ "shape": "torus", "segments": 16, "torus_minor": 0.25 }]
    })";
    geai::proc3d::CompiledMesh tm;
    CHECK(geai::proc3d::compile_recipe_json(torus_json, tm, err));
    CHECK(!tm.indices.empty() && (tm.indices.size() % 3u) == 0u);
    for (size_t i = 0u; i < tm.indices.size(); i += 3u) {
        const auto& v0 = tm.verts[tm.indices[i + 0u]];
        const auto& v1 = tm.verts[tm.indices[i + 1u]];
        const auto& v2 = tm.verts[tm.indices[i + 2u]];
        const float e1x = v1.px - v0.px, e1y = v1.py - v0.py, e1z = v1.pz - v0.pz;
        const float e2x = v2.px - v0.px, e2y = v2.py - v0.py, e2z = v2.pz - v0.pz;
        const float cx = e1y * e2z - e1z * e2y;
        const float cy = e1z * e2x - e1x * e2z;
        const float cz = e1x * e2y - e1y * e2x;
        const float nx = v0.nx + v1.nx + v2.nx;
        const float ny = v0.ny + v1.ny + v2.ny;
        const float nz = v0.nz + v1.nz + v2.nz;
        CHECK(cx * nx + cy * ny + cz * nz > 0.0f);
    }

    // 6. Post-narrowing float overflow rejection
    CHECK(!geai::proc3d::compile_recipe_json(
        R"({"parts":[{"shape":"box","pos":[1e308,0,0]}]})", bad, err));

    // 7. kMaxParts cap rejection (513 parts > 512)
    std::string too_many = R"({"parts":[)";
    for (size_t i = 0u; i < static_cast<size_t>(geai::proc3d::kMaxParts) + 1u; ++i) {
        if (i > 0u) too_many += ',';
        too_many += R"({"shape":"box"})";
    }
    too_many += "]}";
    err.clear();
    CHECK(!geai::proc3d::compile_recipe_json(too_many, bad, err));
    CHECK(!err.empty());

    if (g_failures == 0) {
        std::printf("PASS test_procedural_mesh_3d\n");
        return 0;
    }
    return 1;
}
