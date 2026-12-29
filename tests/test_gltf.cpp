#include "geai/gltf.hpp"
#include "test_support.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using geai::f32;
using geai::u32;
using geai::u8;
using geai::usize;
using geai::gpu::MeshVertex3D;

namespace {

bool approx(f32 a, f32 b, f32 eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

std::vector<MeshVertex3D> make_sample_quad() {
    std::vector<MeshVertex3D> verts(4u);

    verts[0u] = {-1.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.25f, 0.5f, 1.0f, 0.0f, 0.0f};
    verts[1u] = {1.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0.25f, 1.0f, 0.5f, 0.75f, 1.0f, 0.0f};
    verts[2u] = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.5f, 0.25f, 1.0f, 0.5f, 1.0f, 1.0f};
    verts[3u] = {-1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.8f, 0.6f, 0.4f, 1.0f, 0.0f, 1.0f};
    return verts;
}

void verify_mesh_equal(const std::vector<MeshVertex3D>& expected_v,
                       const std::vector<u32>& expected_i,
                       const std::vector<MeshVertex3D>& got_v,
                       const std::vector<u32>& got_i) {
    CHECK(got_v.size() == expected_v.size());
    CHECK(got_i.size() == expected_i.size());
    if (got_v.size() == expected_v.size()) {
        for (usize i = 0; i < expected_v.size(); ++i) {
            CHECK(approx(got_v[i].px, expected_v[i].px));
            CHECK(approx(got_v[i].py, expected_v[i].py));
            CHECK(approx(got_v[i].pz, expected_v[i].pz));
            CHECK(approx(got_v[i].nx, expected_v[i].nx));
            CHECK(approx(got_v[i].ny, expected_v[i].ny));
            CHECK(approx(got_v[i].nz, expected_v[i].nz));
            CHECK(approx(got_v[i].u, expected_v[i].u));
            CHECK(approx(got_v[i].v, expected_v[i].v));
            CHECK(approx(got_v[i].r, expected_v[i].r));
            CHECK(approx(got_v[i].g, expected_v[i].g));
            CHECK(approx(got_v[i].b, expected_v[i].b));
            CHECK(approx(got_v[i].a, expected_v[i].a));
        }
    }
    if (got_i.size() == expected_i.size()) {
        for (usize i = 0; i < expected_i.size(); ++i) {
            CHECK(got_i[i] == expected_i[i]);
        }
    }
}

void test_roundtrip_packed_u16() {
    const std::vector<MeshVertex3D> src_v = make_sample_quad();
    const std::vector<u32> src_i = {0u, 2u, 1u, 0u, 3u, 2u};

    const std::vector<u8> glb = geai::gltf::build_test_glb(
        src_v, src_i, /*use_u32_indices=*/false, /*include_normals=*/true,
        /*include_uvs=*/true, /*include_colors=*/true, /*interleaved=*/false);
    CHECK(glb.size() > 20u);

    std::vector<MeshVertex3D> out_v;
    std::vector<u32> out_i;
    std::string err;
    CHECK(geai::gltf::load_glb_memory(glb, out_v, out_i, err));
    CHECK(err.empty());
    verify_mesh_equal(src_v, src_i, out_v, out_i);
}

void test_roundtrip_interleaved_u32() {
    const std::vector<MeshVertex3D> src_v = make_sample_quad();
    const std::vector<u32> src_i = {0u, 2u, 1u, 0u, 3u, 2u};

    const std::vector<u8> glb = geai::gltf::build_test_glb(
        src_v, src_i, /*use_u32_indices=*/true, /*include_normals=*/true,
        /*include_uvs=*/true, /*include_colors=*/true, /*interleaved=*/true);
    CHECK(glb.size() > 20u);

    std::vector<MeshVertex3D> out_v;
    std::vector<u32> out_i;
    std::string err;
    CHECK(geai::gltf::load_glb_memory(glb, out_v, out_i, err));
    CHECK(err.empty());
    verify_mesh_equal(src_v, src_i, out_v, out_i);
}

void test_auto_normals_and_sequential_indices() {
    // Single triangle in XZ plane with CCW winding looking from +Y -> normal should be (0, 1, 0).
    std::vector<MeshVertex3D> src_v(3u);
    src_v[0u].px = 0.0f; src_v[0u].py = 0.0f; src_v[0u].pz = 0.0f;
    src_v[1u].px = 0.0f; src_v[1u].py = 0.0f; src_v[1u].pz = 1.0f;
    src_v[2u].px = 1.0f; src_v[2u].py = 0.0f; src_v[2u].pz = 0.0f;

    const std::vector<u32> empty_i;
    const std::vector<u8> glb = geai::gltf::build_test_glb(
        src_v, empty_i, /*use_u32_indices=*/false, /*include_normals=*/false,
        /*include_uvs=*/false, /*include_colors=*/false, /*interleaved=*/false);

    std::vector<MeshVertex3D> out_v;
    std::vector<u32> out_i;
    std::string err;
    CHECK(geai::gltf::load_glb_memory(glb, out_v, out_i, err));
    CHECK(err.empty());
    CHECK(out_v.size() == 3u);
    CHECK(out_i.size() == 3u);
    if (out_i.size() == 3u) {
        CHECK(out_i[0u] == 0u && out_i[1u] == 1u && out_i[2u] == 2u);
    }
    for (const MeshVertex3D& v : out_v) {
        CHECK(approx(v.nx, 0.0f));
        CHECK(approx(v.ny, 1.0f));
        CHECK(approx(v.nz, 0.0f));
        CHECK(approx(v.r, 1.0f) && approx(v.g, 1.0f) && approx(v.b, 1.0f) && approx(v.a, 1.0f));
    }
}

std::vector<u8> pack_raw_glb(std::string json_text, std::vector<u8> bin_data) {
    while ((json_text.size() % 4u) != 0u) {
        json_text.push_back(' ');
    }
    while ((bin_data.size() % 4u) != 0u) {
        bin_data.push_back(0u);
    }
    const u32 json_len = static_cast<u32>(json_text.size());
    const u32 bin_len = static_cast<u32>(bin_data.size());
    const u32 total_len = 12u + 8u + json_len + (bin_len > 0u ? (8u + bin_len) : 0u);

    std::vector<u8> out;
    geai::gltf::detail::append_u32_le(out, geai::gltf::kGlbMagic);
    geai::gltf::detail::append_u32_le(out, geai::gltf::kGlbVersion);
    geai::gltf::detail::append_u32_le(out, total_len);
    geai::gltf::detail::append_u32_le(out, json_len);
    geai::gltf::detail::append_u32_le(out, geai::gltf::kChunkTypeJson);
    out.insert(out.end(), json_text.begin(), json_text.end());
    if (bin_len > 0u) {
        geai::gltf::detail::append_u32_le(out, bin_len);
        geai::gltf::detail::append_u32_le(out, geai::gltf::kChunkTypeBin);
        out.insert(out.end(), bin_data.begin(), bin_data.end());
    }
    return out;
}

void test_u8_indices_and_u8_color() {
    // 3 vertices: positions (36 bytes) + VEC3 U8 colors (9 bytes, padded to 12) + U8 indices (3 bytes)
    std::vector<u8> bin;
    const f32 pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    for (f32 f : pos) {
        geai::gltf::detail::append_f32_le(bin, f);
    }
    // Offset 36: 3 x VEC3 UNSIGNED_BYTE colors
    const u8 colors[9] = {255u, 0u, 0u, 0u, 255u, 0u, 0u, 0u, 255u};
    bin.insert(bin.end(), colors, colors + 9);
    // Offset 45: 3 x SCALAR UNSIGNED_BYTE indices
    const u8 idxs[3] = {0u, 1u, 2u};
    bin.insert(bin.end(), idxs, idxs + 3);

    const std::string json = R"({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 48}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 9},
            {"buffer": 0, "byteOffset": 45, "byteLength": 3}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5121, "count": 3, "type": "SCALAR"}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}]
    })";

    const std::vector<u8> glb = pack_raw_glb(json, bin);
    std::vector<MeshVertex3D> out_v;
    std::vector<u32> out_i;
    std::string err;
    CHECK(geai::gltf::load_glb_memory(glb, out_v, out_i, err));
    CHECK(err.empty());
    CHECK(out_v.size() == 3u);
    CHECK(out_i.size() == 3u);
    if (out_v.size() == 3u) {
        CHECK(approx(out_v[0u].r, 1.0f) && approx(out_v[0u].g, 0.0f) && approx(out_v[0u].b, 0.0f) && approx(out_v[0u].a, 1.0f));
        CHECK(approx(out_v[1u].r, 0.0f) && approx(out_v[1u].g, 1.0f) && approx(out_v[1u].b, 0.0f) && approx(out_v[1u].a, 1.0f));
        CHECK(approx(out_v[2u].r, 0.0f) && approx(out_v[2u].g, 0.0f) && approx(out_v[2u].b, 1.0f) && approx(out_v[2u].a, 1.0f));
    }
}

void test_malformed_rejection() {
    const std::vector<MeshVertex3D> src_v = make_sample_quad();
    const std::vector<u32> src_i = {0u, 1u, 2u, 0u, 2u, 3u};
    const std::vector<u8> valid_glb = geai::gltf::build_test_glb(src_v, src_i);

    std::vector<MeshVertex3D> out_v;
    std::vector<u32> out_i;
    std::string err;

    // 1. Too small (< 12 bytes)
    {
        const std::vector<u8> tiny = {0x67u, 0x6Cu, 0x54u, 0x46u};
        CHECK(!geai::gltf::load_glb_memory(tiny, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 2. Bad magic
    {
        std::vector<u8> bad = valid_glb;
        bad[0u] = 0x00u;
        CHECK(!geai::gltf::load_glb_memory(bad, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 3. Bad version
    {
        std::vector<u8> bad = valid_glb;
        const u32 ver1 = 1u;
        std::memcpy(bad.data() + 4u, &ver1, sizeof(ver1));
        CHECK(!geai::gltf::load_glb_memory(bad, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 4. Truncated file (total_length exceeds actual buffer size)
    {
        std::vector<u8> trunc(valid_glb.begin(), valid_glb.end() - 8);
        CHECK(!geai::gltf::load_glb_memory(trunc, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 5. Truncated chunk payload (chunk_length > remaining total_length)
    {
        std::vector<u8> bad = valid_glb;
        const u32 huge_chunk = 0x7FFFFFFFu;
        std::memcpy(bad.data() + 12u, &huge_chunk, sizeof(huge_chunk));
        CHECK(!geai::gltf::load_glb_memory(bad, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 6. OOB accessor byteOffset exceeding bufferView byteLength
    {
        std::vector<u8> bin(36u, 0u);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        CHECK(!geai::gltf::load_glb_memory(glb, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 7. OOB bufferView exceeding BIN chunk size
    {
        std::vector<u8> bin(16u, 0u);
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        CHECK(!geai::gltf::load_glb_memory(glb, out_v, out_i, err));
        CHECK(!err.empty());
    }

    // 8. Out-of-range vertex index in indices accessor
    {
        std::vector<u8> bin(40u, 0u);
        // 3 vertices (36 bytes), then 3 U8 indices: 0, 1, 99 (out of range!)
        bin[36u] = 0u;
        bin[37u] = 1u;
        bin[38u] = 99u;
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 40}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 3}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5121, "count": 3, "type": "SCALAR"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        CHECK(!geai::gltf::load_glb_memory(glb, out_v, out_i, err));
        CHECK(!err.empty());
    }
}

void test_file_roundtrip() {
    const std::vector<MeshVertex3D> src_v = make_sample_quad();
    const std::vector<u32> src_i = {0u, 2u, 1u, 0u, 3u, 2u};
    const std::vector<u8> glb = geai::gltf::build_test_glb(src_v, src_i);

    const std::string temp_path = "test_gltf_roundtrip_tmp.glb";
    {
        std::ofstream ofs(temp_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
        CHECK(ofs.good());
    }

    std::vector<MeshVertex3D> out_v;
    std::vector<u32> out_i;
    std::string err;
    CHECK(geai::gltf::load_glb_file(temp_path, out_v, out_i, err));
    CHECK(err.empty());
    verify_mesh_equal(src_v, src_i, out_v, out_i);

    std::remove(temp_path.c_str());

    // Missing file should fail cleanly.
    CHECK(!geai::gltf::load_glb_file("nonexistent_file_geai_gltf_test.glb", out_v, out_i, err));
    CHECK(!err.empty());
}

void test_pbr_skinned_animated_scene() {
    const std::vector<u8> glb = geai::gltf::build_test_pbr_skinned_glb();
    CHECK(glb.size() > 64u);

    geai::gltf::GltfScene scene;
    std::string err;
    CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
    CHECK(err.empty());

    // Mesh geometry & bounds
    CHECK(scene.verts.size() == 3u);
    CHECK(scene.indices.size() == 3u);
    CHECK(approx(scene.bounds_min.x, 0.0f));
    CHECK(approx(scene.bounds_min.y, 0.0f));
    CHECK(approx(scene.bounds_min.z, 0.0f));
    CHECK(approx(scene.bounds_max.x, 2.0f));
    CHECK(approx(scene.bounds_max.y, 3.0f));
    CHECK(approx(scene.bounds_max.z, 0.0f));

    // Skin weights (JOINTS_0 / WEIGHTS_0)
    CHECK(scene.skin_weights.size() == 3u);
    if (scene.skin_weights.size() == 3u) {
        CHECK(scene.skin_weights[0u].joints[0u] == 0u);
        CHECK(scene.skin_weights[0u].joints[1u] == 1u);
        CHECK(approx(scene.skin_weights[0u].weights[0u], 1.0f));
        CHECK(approx(scene.skin_weights[1u].weights[0u], 0.5f));
        CHECK(approx(scene.skin_weights[1u].weights[1u], 0.5f));
        CHECK(scene.skin_weights[2u].joints[0u] == 1u);
        CHECK(approx(scene.skin_weights[2u].weights[0u], 0.75f));
        CHECK(approx(scene.skin_weights[2u].weights[1u], 0.25f));
    }

    // Embedded images
    CHECK(scene.images.size() == 1u);
    if (scene.images.size() == 1u) {
        CHECK(scene.images[0u].name == "albedo_png");
        CHECK(scene.images[0u].mime_type == "image/png");
        CHECK(scene.images[0u].bytes.size() == 69u);
        if (scene.images[0u].bytes.size() >= 4u) {
            CHECK(scene.images[0u].bytes[0u] == 0x89u);
            CHECK(scene.images[0u].bytes[1u] == 0x50u);
            CHECK(scene.images[0u].bytes[2u] == 0x4Eu);
            CHECK(scene.images[0u].bytes[3u] == 0x47u);
        }
    }

    // PBR material
    CHECK(scene.materials.size() == 1u);
    if (scene.materials.size() == 1u) {
        const geai::gltf::GltfMaterial& m = scene.materials[0u];
        CHECK(m.name == "TestPbrMat");
        CHECK(approx(m.base_color[0u], 0.8f));
        CHECK(approx(m.base_color[1u], 0.4f));
        CHECK(approx(m.base_color[2u], 0.2f));
        CHECK(approx(m.base_color[3u], 1.0f));
        CHECK(approx(m.metallic, 0.75f));
        CHECK(approx(m.roughness, 0.25f));
        CHECK(approx(m.emissive[0u], 0.1f));
        CHECK(approx(m.emissive[1u], 0.2f));
        CHECK(approx(m.emissive[2u], 0.3f));
        CHECK(m.albedo_image_idx == 0);
        CHECK(m.normal_image_idx == 0);
        CHECK(m.orm_image_idx == 0);
    }

    // Skin & inverse bind matrices
    CHECK(scene.skins.size() == 1u);
    if (scene.skins.size() == 1u) {
        const geai::gltf::GltfSkin& s = scene.skins[0u];
        CHECK(s.name == "TestSkin");
        CHECK(s.joint_nodes.size() == 2u);
        if (s.joint_nodes.size() == 2u) {
            CHECK(s.joint_nodes[0u] == 1u);
            CHECK(s.joint_nodes[1u] == 2u);
        }
        CHECK(s.inverse_bind_matrices.size() == 2u);
        if (s.inverse_bind_matrices.size() == 2u) {
            CHECK(approx(s.inverse_bind_matrices[0u].m[0u], 1.0f));
            CHECK(approx(s.inverse_bind_matrices[0u].m[15u], 1.0f));
            CHECK(approx(s.inverse_bind_matrices[1u].m[13u], -1.0f));
        }
    }

    // Animation clip
    CHECK(scene.animations.size() == 1u);
    if (scene.animations.size() == 1u) {
        const geai::gltf::GltfAnimClip& clip = scene.animations[0u];
        CHECK(clip.name == "TestMove");
        CHECK(approx(clip.duration, 1.5f));
        CHECK(clip.channels.size() == 1u);
        if (clip.channels.size() == 1u) {
            const geai::gltf::GltfAnimChannel& ch = clip.channels[0u];
            CHECK(ch.target_node == 1u);
            CHECK(ch.path == "translation");
            CHECK(ch.times.size() == 2u);
            CHECK(ch.values.size() == 6u);
            if (ch.times.size() == 2u && ch.values.size() == 6u) {
                CHECK(approx(ch.times[0u], 0.0f));
                CHECK(approx(ch.times[1u], 1.5f));
                CHECK(approx(ch.values[3u], 1.0f));
                CHECK(approx(ch.values[4u], 2.0f));
                CHECK(approx(ch.values[5u], 3.0f));
            }
        }
    }

    // File round-trip for load_glb_scene_file
    const std::string temp_path = "test_gltf_scene_tmp.glb";
    {
        std::ofstream ofs(temp_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
        CHECK(ofs.good());
    }
    geai::gltf::GltfScene file_scene;
    CHECK(geai::gltf::load_glb_scene_file(temp_path, file_scene, err));
    CHECK(err.empty());
    CHECK(file_scene.verts.size() == 3u);
    CHECK(file_scene.materials.size() == 1u);
    CHECK(file_scene.images.size() == 1u);
    CHECK(file_scene.skins.size() == 1u);
    CHECK(file_scene.animations.size() == 1u);
    std::remove(temp_path.c_str());

    // Error handling: null buffer & missing file
    CHECK(!geai::gltf::load_glb_scene_memory(nullptr, 0u, scene, err));
    CHECK(!err.empty());
    CHECK(!geai::gltf::load_glb_scene_file("nonexistent_scene_geai_gltf_test.glb", scene, err));
    CHECK(!err.empty());
}

void test_scene_skin_and_animation_validation() {
    // Minimal binary buffer:
    //   0..35:   3 x VEC3 positions (36 bytes)
    //   36..99:  1 x MAT4 inverseBindMatrix (64 bytes)
    //   100..107: 2 x SCALAR float times (8 bytes)
    //   108..119: 1 x VEC3 float output value (12 bytes)
    //   120..191: 6 x VEC3 float output values (72 bytes)
    std::vector<u8> bin;
    const f32 pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    for (f32 f : pos) {
        geai::gltf::detail::append_f32_le(bin, f);
    }
    for (int i = 0; i < 16; ++i) {
        geai::gltf::detail::append_f32_le(bin, (i % 5 == 0) ? 1.0f : 0.0f);
    }
    geai::gltf::detail::append_f32_le(bin, 0.0f);
    geai::gltf::detail::append_f32_le(bin, 1.0f);
    for (int i = 0; i < 3; ++i) {
        geai::gltf::detail::append_f32_le(bin, 0.0f);
    }
    for (int i = 0; i < 18; ++i) {
        geai::gltf::detail::append_f32_le(bin, 0.0f);
    }

    geai::gltf::GltfScene scene;
    std::string err;

    // 1. Skin inverseBindMatrices count (1) < joint_nodes size (2) must be rejected.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 192}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 64}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 1, "type": "MAT4"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "skins": [{"name": "ShortIbm", "joints": [0, 1], "inverseBindMatrices": 1}]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 2. Animation sampler output count (1) != input count (2) for LINEAR must be rejected.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 192}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 100, "byteLength": 8},
                {"buffer": 0, "byteOffset": 108, "byteLength": 12}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 1, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "animations": [{
                "name": "BadCounts",
                "samplers": [{"input": 1, "output": 2, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
            }]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 3. Animation sampler CUBICSPLINE interpolation must be rejected with clear error.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 192}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 100, "byteLength": 8},
                {"buffer": 0, "byteOffset": 120, "byteLength": 72}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "animations": [{
                "name": "CubicSplineAnim",
                "samplers": [{"input": 1, "output": 2, "interpolation": "CUBICSPLINE"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
            }]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(err.find("CUBICSPLINE") != std::string::npos);
    }
}

void transform_point_row(const f32 p[3], const geai::gpu::Mat4& m, f32 out[3]) {
    out[0] = p[0] * m.m[0] + p[1] * m.m[4] + p[2] * m.m[8] + m.m[12];
    out[1] = p[0] * m.m[1] + p[1] * m.m[5] + p[2] * m.m[9] + m.m[13];
    out[2] = p[0] * m.m[2] + p[1] * m.m[6] + p[2] * m.m[10] + m.m[14];
}

void test_parent_child_hierarchy_propagation() {
    // Build a GLB with a 2-bone hierarchy:
    //   Node 0: mesh node (mesh=0, skin=0)
    //   Node 1: ParentJoint, rest translation=(0, 1, 0), children=[2]
    //   Node 2: ChildJoint,  rest translation=(2, 0, 0) -> rest world=(2, 1, 0)
    //   IBM[0] = T(0, -1, 0), IBM[1] = T(-2, -1, 0)
    //   Anim 0 ("RotateAndMoveParent", duration 1.0):
    //     Node 1 translation: t=0 -> (0, 1, 0), t=1 -> (10, 1, 0)
    //     Node 1 rotation:    t=0 -> (0, 0, 0, 1), t=1 -> +90 deg around Z (0, 0, sin(45), cos(45))
    constexpr f32 kHalfSqrt2 = 0.7071067811865475f;
    std::vector<u8> bin;

    // 0: POSITION (3 x VEC3 FLOAT, 36 bytes)
    const usize pos_off = bin.size();
    const f32 pos[9] = {0.0f, 0.0f, 0.0f, 2.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    for (f32 f : pos) geai::gltf::detail::append_f32_le(bin, f);

    // 1: inverseBindMatrices (2 x MAT4 FLOAT, 128 bytes)
    const usize ibm_off = bin.size();
    const f32 ibm0[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, -1.0f, 0.0f, 1.0f,
    };
    const f32 ibm1[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        -2.0f, -1.0f, 0.0f, 1.0f,
    };
    for (f32 f : ibm0) geai::gltf::detail::append_f32_le(bin, f);
    for (f32 f : ibm1) geai::gltf::detail::append_f32_le(bin, f);

    // 2: times (2 x SCALAR FLOAT, 8 bytes)
    const usize t_off = bin.size();
    geai::gltf::detail::append_f32_le(bin, 0.0f);
    geai::gltf::detail::append_f32_le(bin, 1.0f);

    // 3: parent translations (2 x VEC3 FLOAT, 24 bytes)
    const usize tr_off = bin.size();
    const f32 tr_vals[6] = {0.0f, 1.0f, 0.0f, 10.0f, 1.0f, 0.0f};
    for (f32 f : tr_vals) geai::gltf::detail::append_f32_le(bin, f);

    // 4: parent rotations (2 x VEC4 FLOAT, 32 bytes)
    const usize rot_off = bin.size();
    const f32 rot_vals[8] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, kHalfSqrt2, kHalfSqrt2};
    for (f32 f : rot_vals) geai::gltf::detail::append_f32_le(bin, f);

    const std::string json =
        "{"
        "\"asset\":{\"version\":\"2.0\"},"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
        "\"bufferViews\":["
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(pos_off) + ",\"byteLength\":36},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(ibm_off) + ",\"byteLength\":128},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(t_off) + ",\"byteLength\":8},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(tr_off) + ",\"byteLength\":24},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(rot_off) + ",\"byteLength\":32}"
        "],"
        "\"accessors\":["
            "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
            "{\"bufferView\":1,\"componentType\":5126,\"count\":2,\"type\":\"MAT4\"},"
            "{\"bufferView\":2,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"},"
            "{\"bufferView\":3,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"},"
            "{\"bufferView\":4,\"componentType\":5126,\"count\":2,\"type\":\"VEC4\"}"
        "],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}],"
        "\"nodes\":["
            "{\"name\":\"MeshNode\",\"mesh\":0,\"skin\":0},"
            "{\"name\":\"ParentJoint\",\"translation\":[0,1,0],\"children\":[2]},"
            "{\"name\":\"ChildJoint\",\"translation\":[2,0,0]}"
        "],"
        "\"skins\":[{\"name\":\"ArmSkin\",\"joints\":[1,2],\"inverseBindMatrices\":1}],"
        "\"animations\":[{"
            "\"name\":\"RotateAndMoveParent\","
            "\"samplers\":["
                "{\"input\":2,\"output\":3,\"interpolation\":\"LINEAR\"},"
                "{\"input\":2,\"output\":4,\"interpolation\":\"LINEAR\"}"
            "],"
            "\"channels\":["
                "{\"sampler\":0,\"target\":{\"node\":1,\"path\":\"translation\"}},"
                "{\"sampler\":1,\"target\":{\"node\":1,\"path\":\"rotation\"}}"
            "]"
        "}]"
        "}";

    const std::vector<u8> glb = pack_raw_glb(json, bin);
    geai::gltf::GltfScene scene;
    std::string err;
    CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
    CHECK(err.empty());

    // Verify parsed node hierarchy and parent links.
    CHECK(scene.nodes.size() == 3u);
    if (scene.nodes.size() == 3u) {
        CHECK(scene.nodes[0u].mesh_idx == 0);
        CHECK(scene.nodes[0u].skin_idx == 0);
        CHECK(scene.nodes[1u].parent == -1);
        CHECK(scene.nodes[1u].children.size() == 1u);
        CHECK(scene.nodes[2u].parent == 1);
        CHECK(approx(scene.nodes[1u].translation[1u], 1.0f));
        CHECK(approx(scene.nodes[2u].translation[0u], 2.0f));
    }

    // At t = 0.0 (rest pose), both skin matrices should be identity.
    std::vector<geai::gpu::Mat4> bones;
    CHECK(geai::gltf::evaluate_skin_matrices(scene, 0u, 0u, 0.0f, false, bones) == 2u);
    if (bones.size() == 2u) {
        const f32 child_bind_pt[3] = {2.0f, 1.0f, 0.0f};
        f32 out_pt[3]{};
        transform_point_row(child_bind_pt, bones[1u], out_pt);
        CHECK(approx(out_pt[0], 2.0f, 1e-4f));
        CHECK(approx(out_pt[1], 1.0f, 1e-4f));
        CHECK(approx(out_pt[2], 0.0f, 1e-4f));
    }

    // At t = 1.0, parent moved to (10, 1, 0) and rotated +90 deg around Z.
    // Child local (2, 0, 0) rotates to (0, 2, 0) and translates to (10, 3, 0)!
    CHECK(geai::gltf::evaluate_skin_matrices(scene, 0u, 0u, 1.0f, false, bones) == 2u);
    if (bones.size() == 2u) {
        const f32 parent_bind_pt[3] = {0.0f, 1.0f, 0.0f};
        f32 p_out[3]{};
        transform_point_row(parent_bind_pt, bones[0u], p_out);
        CHECK(approx(p_out[0], 10.0f, 1e-4f));
        CHECK(approx(p_out[1], 1.0f, 1e-4f));
        CHECK(approx(p_out[2], 0.0f, 1e-4f));

        const f32 child_bind_pt[3] = {2.0f, 1.0f, 0.0f};
        f32 c_out[3]{};
        transform_point_row(child_bind_pt, bones[1u], c_out);
        CHECK(approx(c_out[0], 10.0f, 1e-4f));
        CHECK(approx(c_out[1], 3.0f, 1e-4f));
        CHECK(approx(c_out[2], 0.0f, 1e-4f));
    }

    // Verify cyclic node hierarchy is rejected cleanly.
    {
        std::vector<u8> cycle_bin(36u, 0u);
        const std::string cycle_json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [
                {"name": "A", "children": [1]},
                {"name": "B", "children": [0]}
            ]
        })";
        const std::vector<u8> cycle_glb = pack_raw_glb(cycle_json, cycle_bin);
        geai::gltf::GltfScene bad_scene;
        std::string cycle_err;
        CHECK(!geai::gltf::load_glb_scene_memory(cycle_glb.data(), cycle_glb.size(), bad_scene, cycle_err));
        CHECK(!cycle_err.empty());
    }
}

void test_blend_skin_matrices() {
    constexpr f32 kHalfSqrt2 = 0.7071067811865475f;

    geai::gltf::GltfScene scene;
    geai::gltf::GltfNode bone0;
    bone0.name = "Root";
    bone0.parent = -1;
    scene.nodes.push_back(bone0);

    geai::gltf::GltfSkin skin;
    skin.name = "SingleBoneSkin";
    skin.joint_nodes = {0u};
    skin.inverse_bind_matrices = {geai::gltf::detail::mat4_identity()};
    scene.skins.push_back(skin);

    // Clip A: translate (0, 0, 0), rotate 0 deg around Z
    geai::gltf::GltfAnimClip clip_a;
    clip_a.name = "Idle";
    clip_a.duration = 1.0f;
    {
        geai::gltf::GltfAnimChannel ch_t;
        ch_t.target_node = 0u;
        ch_t.path = "translation";
        ch_t.times = {0.0f, 1.0f};
        ch_t.values = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        clip_a.channels.push_back(ch_t);

        geai::gltf::GltfAnimChannel ch_r;
        ch_r.target_node = 0u;
        ch_r.path = "rotation";
        ch_r.times = {0.0f, 1.0f};
        ch_r.values = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        clip_a.channels.push_back(ch_r);
    }
    scene.animations.push_back(clip_a);

    // Clip B: translate (4, 8, 0), rotate +90 deg around Z
    geai::gltf::GltfAnimClip clip_b;
    clip_b.name = "Action";
    clip_b.duration = 1.0f;
    {
        geai::gltf::GltfAnimChannel ch_t;
        ch_t.target_node = 0u;
        ch_t.path = "translation";
        ch_t.times = {0.0f, 1.0f};
        ch_t.values = {4.0f, 8.0f, 0.0f, 4.0f, 8.0f, 0.0f};
        clip_b.channels.push_back(ch_t);

        geai::gltf::GltfAnimChannel ch_r;
        ch_r.target_node = 0u;
        ch_r.path = "rotation";
        ch_r.times = {0.0f, 1.0f};
        ch_r.values = {0.0f, 0.0f, kHalfSqrt2, kHalfSqrt2, 0.0f, 0.0f, kHalfSqrt2, kHalfSqrt2};
        clip_b.channels.push_back(ch_r);
    }
    scene.animations.push_back(clip_b);

    std::vector<geai::gpu::Mat4> bones0;
    std::vector<geai::gpu::Mat4> bones_half;
    std::vector<geai::gpu::Mat4> bones1;

    // alpha = 0.0 -> matches Clip A
    CHECK(geai::gltf::blend_skin_matrices(scene, 0u, 0u, 0.5f, 1u, 0.5f, 0.0f, true, bones0) == 1u);
    if (bones0.size() == 1u) {
        CHECK(approx(bones0[0u].m[12], 0.0f, 1e-4f));
        CHECK(approx(bones0[0u].m[13], 0.0f, 1e-4f));
        CHECK(approx(bones0[0u].m[0], 1.0f, 1e-4f));
        CHECK(approx(bones0[0u].m[1], 0.0f, 1e-4f));
    }

    // alpha = 0.5 -> translation (2, 4, 0), rotation +45 deg around Z
    CHECK(geai::gltf::blend_skin_matrices(scene, 0u, 0u, 0.5f, 1u, 0.5f, 0.5f, true, bones_half) == 1u);
    if (bones_half.size() == 1u) {
        CHECK(approx(bones_half[0u].m[12], 2.0f, 1e-4f));
        CHECK(approx(bones_half[0u].m[13], 4.0f, 1e-4f));
        CHECK(approx(bones_half[0u].m[0], kHalfSqrt2, 1e-4f));
        CHECK(approx(bones_half[0u].m[1], kHalfSqrt2, 1e-4f));
        CHECK(approx(bones_half[0u].m[4], -kHalfSqrt2, 1e-4f));
        CHECK(approx(bones_half[0u].m[5], kHalfSqrt2, 1e-4f));
    }

    // alpha = 1.0 -> matches Clip B: translation (4, 8, 0), rotation +90 deg around Z
    CHECK(geai::gltf::blend_skin_matrices(scene, 0u, 0u, 0.5f, 1u, 0.5f, 1.0f, true, bones1) == 1u);
    if (bones1.size() == 1u) {
        CHECK(approx(bones1[0u].m[12], 4.0f, 1e-4f));
        CHECK(approx(bones1[0u].m[13], 8.0f, 1e-4f));
        CHECK(approx(bones1[0u].m[0], 0.0f, 1e-4f));
        CHECK(approx(bones1[0u].m[1], 1.0f, 1e-4f));
        CHECK(approx(bones1[0u].m[4], -1.0f, 1e-4f));
        CHECK(approx(bones1[0u].m[5], 0.0f, 1e-4f));
    }
}

void test_multi_primitive_multi_material_glb() {
    // 2 meshes, 3 total primitives, 3 materials:
    //   Mesh 0 (Node 0): prim 0 (mat 0, 3 verts), prim 1 (mat 1, 3 verts)
    //   Mesh 1 (Node 1): prim 0 (mat 2, 3 verts)
    std::vector<u8> bin;

    const usize p0_off = bin.size();
    const f32 tri0[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    for (f32 f : tri0) geai::gltf::detail::append_f32_le(bin, f);

    const usize p1_off = bin.size();
    const f32 tri1[9] = {10.0f, 0.0f, 0.0f, 11.0f, 0.0f, 0.0f, 10.0f, 1.0f, 0.0f};
    for (f32 f : tri1) geai::gltf::detail::append_f32_le(bin, f);

    const usize p2_off = bin.size();
    const f32 tri2[9] = {20.0f, 0.0f, 0.0f, 21.0f, 0.0f, 0.0f, 20.0f, 1.0f, 0.0f};
    for (f32 f : tri2) geai::gltf::detail::append_f32_le(bin, f);

    const usize idx_off = bin.size();
    geai::gltf::detail::append_u16_le(bin, 0u);
    geai::gltf::detail::append_u16_le(bin, 1u);
    geai::gltf::detail::append_u16_le(bin, 2u);
    geai::gltf::detail::append_u16_le(bin, 0u);  // pad to 4 bytes

    const std::string json =
        "{"
        "\"asset\":{\"version\":\"2.0\"},"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
        "\"bufferViews\":["
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(p0_off) + ",\"byteLength\":36},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(p1_off) + ",\"byteLength\":36},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(p2_off) + ",\"byteLength\":36},"
            "{\"buffer\":0,\"byteOffset\":" + std::to_string(idx_off) + ",\"byteLength\":6}"
        "],"
        "\"accessors\":["
            "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
            "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
            "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
            "{\"bufferView\":3,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}"
        "],"
        "\"materials\":["
            "{\"name\":\"MatRed\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0,0,1]}},"
            "{\"name\":\"MatGreen\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0,1,0,1]}},"
            "{\"name\":\"MatBlue\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0,0,1,1]}}"
        "],"
        "\"nodes\":["
            "{\"name\":\"BodyNode\",\"mesh\":0},"
            "{\"name\":\"ArmorNode\",\"mesh\":1}"
        "],"
        "\"meshes\":["
            "{\"primitives\":["
                "{\"attributes\":{\"POSITION\":0},\"indices\":3,\"material\":0},"
                "{\"attributes\":{\"POSITION\":1},\"indices\":3,\"material\":1}"
            "]},"
            "{\"primitives\":["
                "{\"attributes\":{\"POSITION\":2},\"indices\":3,\"material\":2}"
            "]}"
        "]"
        "}";

    const std::vector<u8> glb = pack_raw_glb(json, bin);
    geai::gltf::GltfScene scene;
    std::string err;
    CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
    CHECK(err.empty());

    CHECK(scene.materials.size() == 3u);
    CHECK(scene.verts.size() == 9u);
    CHECK(scene.indices.size() == 9u);
    CHECK(scene.submeshes.size() == 3u);

    if (scene.submeshes.size() == 3u) {
        CHECK(scene.submeshes[0u].first_index == 0u);
        CHECK(scene.submeshes[0u].index_count == 3u);
        CHECK(scene.submeshes[0u].material_idx == 0);
        CHECK(scene.submeshes[0u].node_idx == 0);

        CHECK(scene.submeshes[1u].first_index == 3u);
        CHECK(scene.submeshes[1u].index_count == 3u);
        CHECK(scene.submeshes[1u].material_idx == 1);
        CHECK(scene.submeshes[1u].node_idx == 0);

        CHECK(scene.submeshes[2u].first_index == 6u);
        CHECK(scene.submeshes[2u].index_count == 3u);
        CHECK(scene.submeshes[2u].material_idx == 2);
        CHECK(scene.submeshes[2u].node_idx == 1);
    }

    if (scene.indices.size() == 9u && scene.verts.size() == 9u) {
        for (u32 k = 0u; k < 9u; ++k) {
            CHECK(scene.indices[k] == k);
        }
        CHECK(approx(scene.verts[0u].px, 0.0f));
        CHECK(approx(scene.verts[3u].px, 10.0f));
        CHECK(approx(scene.verts[6u].px, 20.0f));
        CHECK(approx(scene.bounds_min.x, 0.0f));
        CHECK(approx(scene.bounds_max.x, 21.0f));
    }
}

void test_step_interpolation_missing_target_node_and_oob_indices() {
    // Shared binary buffer:
    //   0..35:  3 x VEC3 positions (36 bytes)
    //   36..43: 2 x SCALAR float times [0.0, 1.0] (8 bytes)
    //   44..67: 2 x VEC3 float translations [(1, 2, 3), (11, 22, 33)] (24 bytes)
    std::vector<u8> bin;
    const f32 pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    for (f32 f : pos) geai::gltf::detail::append_f32_le(bin, f);
    geai::gltf::detail::append_f32_le(bin, 0.0f);
    geai::gltf::detail::append_f32_le(bin, 1.0f);
    const f32 tr[6] = {1.0f, 2.0f, 3.0f, 11.0f, 22.0f, 33.0f};
    for (f32 f : tr) geai::gltf::detail::append_f32_le(bin, f);

    // 1. STEP interpolation holds k0 until k1 is reached.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 68}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 8},
                {"buffer": 0, "byteOffset": 44, "byteLength": 24}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"name": "Joint0"}],
            "skins": [{"name": "StepSkin", "joints": [0]}],
            "animations": [{
                "name": "StepAnim",
                "samplers": [{"input": 1, "output": 2, "interpolation": "STEP"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
            }]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        geai::gltf::GltfScene scene;
        std::string err;
        CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(err.empty());
        CHECK(scene.animations.size() == 1u);
        if (scene.animations.size() == 1u && scene.animations[0u].channels.size() == 1u) {
            CHECK(scene.animations[0u].channels[0u].step_interpolation);
        }

        std::vector<geai::gpu::Mat4> bones_mid;
        CHECK(geai::gltf::evaluate_skin_matrices(scene, 0u, 0u, 0.75f, false, bones_mid) == 1u);
        if (bones_mid.size() == 1u) {
            CHECK(approx(bones_mid[0u].m[12], 1.0f, 1e-4f));
            CHECK(approx(bones_mid[0u].m[13], 2.0f, 1e-4f));
            CHECK(approx(bones_mid[0u].m[14], 3.0f, 1e-4f));
        }

        std::vector<geai::gpu::Mat4> bones_end;
        CHECK(geai::gltf::evaluate_skin_matrices(scene, 0u, 0u, 1.0f, false, bones_end) == 1u);
        if (bones_end.size() == 1u) {
            CHECK(approx(bones_end[0u].m[12], 11.0f, 1e-4f));
            CHECK(approx(bones_end[0u].m[13], 22.0f, 1e-4f));
            CHECK(approx(bones_end[0u].m[14], 33.0f, 1e-4f));
        }
    }

    // 2. Animation channel without target.node is skipped (glTF 2.0 section 5.7.1) instead of animating node 0.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 68}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 8},
                {"buffer": 0, "byteOffset": 44, "byteLength": 24}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"name": "Node0"}],
            "animations": [{
                "name": "NoNodeAnim",
                "samplers": [{"input": 1, "output": 2, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"path": "translation"}}]
            }]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        geai::gltf::GltfScene scene;
        std::string err;
        CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(err.empty());
        CHECK(scene.animations.size() == 1u);
        if (scene.animations.size() == 1u) {
            CHECK(scene.animations[0u].channels.empty());
        }
    }

    // 3. Animation channel missing target object entirely must be rejected.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 68}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 8},
                {"buffer": 0, "byteOffset": 44, "byteLength": 24}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "animations": [{
                "name": "MissingTarget",
                "samplers": [{"input": 1, "output": 2, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0}]
            }]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        geai::gltf::GltfScene scene;
        std::string err;
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 4. Out-of-bounds primitive material_idx must be rejected.
    {
        const std::string json = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 36}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "materials": [{"name": "OnlyMat"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 5}]}]
        })";
        const std::vector<u8> glb = pack_raw_glb(json, bin);
        geai::gltf::GltfScene scene;
        std::string err;
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 5. blend_skin_matrices preserves decomposed rest TRS for a has_matrix node when only one clip animates it.
    {
        geai::gltf::GltfScene scene;
        geai::gltf::GltfNode bone0;
        bone0.name = "MatrixBone";
        bone0.has_matrix = true;
        bone0.matrix = geai::gltf::detail::mat4_identity();
        bone0.matrix.m[12] = 10.0f;
        bone0.matrix.m[13] = 20.0f;
        bone0.matrix.m[14] = 0.0f;
        scene.nodes.push_back(bone0);

        geai::gltf::GltfSkin skin;
        skin.joint_nodes = {0u};
        skin.inverse_bind_matrices = {geai::gltf::detail::mat4_identity()};
        scene.skins.push_back(skin);

        // Clip 0: empty (rest pose from matrix -> translation (10, 20, 0))
        geai::gltf::GltfAnimClip clip_rest;
        clip_rest.duration = 1.0f;
        scene.animations.push_back(clip_rest);

        // Clip 1: animates translation to (30, 40, 0)
        geai::gltf::GltfAnimClip clip_move;
        clip_move.duration = 1.0f;
        geai::gltf::GltfAnimChannel ch;
        ch.target_node = 0u;
        ch.path = "translation";
        ch.times = {0.0f, 1.0f};
        ch.values = {30.0f, 40.0f, 0.0f, 30.0f, 40.0f, 0.0f};
        clip_move.channels.push_back(ch);
        scene.animations.push_back(clip_move);

        std::vector<geai::gpu::Mat4> blended;
        CHECK(geai::gltf::blend_skin_matrices(scene, 0u, 0u, 0.0f, 1u, 0.0f, 0.5f, false, blended) == 1u);
        if (blended.size() == 1u) {
            CHECK(approx(blended[0u].m[12], 20.0f, 1e-4f));
            CHECK(approx(blended[0u].m[13], 30.0f, 1e-4f));
        }
    }
}

std::vector<u8> pack_raw_glb_for_test(const std::string& json_str, const std::vector<u8>& bin_data) {
    std::string padded_json = json_str;
    while ((padded_json.size() & 3u) != 0u) {
        padded_json.push_back(' ');
    }
    std::vector<u8> padded_bin = bin_data;
    while ((padded_bin.size() & 3u) != 0u) {
        padded_bin.push_back(0u);
    }
    const u32 total_len = static_cast<u32>(
        12u + 8u + padded_json.size() + (padded_bin.empty() ? 0u : (8u + padded_bin.size())));
    std::vector<u8> out;
    out.reserve(total_len);
    auto push_u32 = [&](u32 v) {
        const usize pos = out.size();
        out.resize(pos + 4u);
        std::memcpy(out.data() + pos, &v, 4u);
    };
    push_u32(geai::gltf::kGlbMagic);
    push_u32(geai::gltf::kGlbVersion);
    push_u32(total_len);
    push_u32(static_cast<u32>(padded_json.size()));
    push_u32(geai::gltf::kChunkTypeJson);
    out.insert(out.end(), padded_json.begin(), padded_json.end());
    if (!padded_bin.empty()) {
        push_u32(static_cast<u32>(padded_bin.size()));
        push_u32(geai::gltf::kChunkTypeBin);
        out.insert(out.end(), padded_bin.begin(), padded_bin.end());
    }
    return out;
}

void test_amplification_dos_limits() {
    geai::gltf::GltfScene scene;
    std::string err;

    // 1. Embedded image byte amplification: 200 images aliasing a single 1 MiB bufferView (> 128 MiB cap).
    {
        std::vector<u8> bin(1024u * 1024u, 0u);
        // 3 vertices at start of BIN (first 36 bytes)
        const f32 tri[9] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
        std::memcpy(bin.data(), tri, sizeof(tri));

        std::string images_json = "[";
        for (usize i = 0u; i < 200u; ++i) {
            if (i > 0u) images_json.push_back(',');
            images_json += "{\"bufferView\":1,\"mimeType\":\"image/png\"}";
        }
        images_json.push_back(']');

        const std::string json_str =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"buffers\":[{\"byteLength\":1048576}],"
            "\"bufferViews\":["
            "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
            "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":1048576}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}],"
            "\"images\":" + images_json + "}";

        const std::vector<u8> glb = pack_raw_glb_for_test(json_str, bin);
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 2. Image count cap (> kMaxGlbImages).
    {
        const std::vector<u8> bin(36u, 0u);
        std::string images_json = "[";
        for (usize i = 0u; i < geai::gltf::kMaxGlbImages + 1u; ++i) {
            if (i > 0u) images_json.push_back(',');
            images_json += "{}";
        }
        images_json.push_back(']');

        const std::string json_str =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"buffers\":[{\"byteLength\":36}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
            "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}],"
            "\"images\":" + images_json + "}";

        const std::vector<u8> glb = pack_raw_glb_for_test(json_str, bin);
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 3. Cumulative vertex amplification: 210 primitives aliasing one 10,000-vertex accessor (2.1M > 2M cap).
    {
        constexpr usize kVertsPerPrim = 10000u;
        constexpr usize kPrimByteLen = kVertsPerPrim * 12u;
        const std::vector<u8> bin(kPrimByteLen, 0u);
        std::string prims_json = "[";
        for (usize i = 0u; i < 210u; ++i) {
            if (i > 0u) prims_json.push_back(',');
            prims_json += "{\"attributes\":{\"POSITION\":0}}";
        }
        prims_json.push_back(']');

        const std::string json_str =
            "{\"asset\":{\"version\":\"2.0\"},"
            "\"buffers\":[{\"byteLength\":" + std::to_string(kPrimByteLen) + "}],"
            "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" + std::to_string(kPrimByteLen) + "}],"
            "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":" + std::to_string(kVertsPerPrim) + ",\"type\":\"VEC3\"}],"
            "\"meshes\":[{\"primitives\":" + prims_json + "}]}";

        const std::vector<u8> glb = pack_raw_glb_for_test(json_str, bin);
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }
}

void test_core_fixes_pbr_v2_instancing_skin_and_keys() {
    // 1. Decreasing animation keyframe times must be rejected.
    {
        std::vector<u8> bin;
        const f32 pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        for (f32 f : pos) geai::gltf::detail::append_f32_le(bin, f);
        geai::gltf::detail::append_f32_le(bin, 1.0f);
        geai::gltf::detail::append_f32_le(bin, 0.5f);  // Non-monotonic!
        const f32 tr[6] = {0, 0, 0, 1, 2, 3};
        for (f32 f : tr) geai::gltf::detail::append_f32_le(bin, f);

        const std::string json_str = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 68}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 8},
                {"buffer": 0, "byteOffset": 44, "byteLength": 24}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"mesh": 0}],
            "animations": [{
                "name": "BadTimes",
                "samplers": [{"input": 1, "output": 2, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
            }]
        })";
        const std::vector<u8> glb = pack_raw_glb_for_test(json_str, bin);
        geai::gltf::GltfScene scene;
        std::string err;
        CHECK(!geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(!err.empty());
    }

    // 2. PBR v2 fields + multi-node instancing with static world transforms.
    {
        std::vector<u8> bin;
        const f32 pos[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        for (f32 f : pos) geai::gltf::detail::append_f32_le(bin, f);
        // Minimal 4-byte placeholder image view for texture tests.
        bin.push_back(0x89u); bin.push_back(0x50u); bin.push_back(0x4Eu); bin.push_back(0x47u);

        const std::string json_str = R"({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 40}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 4}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
            ],
            "images": [{"bufferView": 1, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [{
                "name": "PbrV2",
                "alphaMode": "MASK",
                "alphaCutoff": 0.35,
                "doubleSided": true,
                "normalTexture": {"index": 0, "scale": 1.75},
                "occlusionTexture": {"index": 0},
                "emissiveTexture": {"index": 0}
            }],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
            "nodes": [
                {"name": "InstA", "mesh": 0, "translation": [5, 0, 0]},
                {"name": "InstB", "mesh": 0, "translation": [10, 2, 0]}
            ]
        })";
        const std::vector<u8> glb = pack_raw_glb_for_test(json_str, bin);
        geai::gltf::GltfScene scene;
        std::string err;
        CHECK(geai::gltf::load_glb_scene_memory(glb.data(), glb.size(), scene, err));
        CHECK(scene.materials.size() == 1u);
        if (scene.materials.size() == 1u) {
            const auto& m = scene.materials[0u];
            CHECK(m.emissive_image_idx == 0);
            CHECK(m.occlusion_image_idx == 0);
            CHECK(approx(m.normal_scale, 1.75f));
            CHECK(m.alpha_mode == 1u);
            CHECK(approx(m.alpha_cutoff, 0.35f));
            CHECK(m.double_sided);
        }
        CHECK(scene.submeshes.size() == 2u);
        CHECK(scene.verts.size() == 6u);
        if (scene.verts.size() == 6u) {
            CHECK(approx(scene.verts[0u].px, 5.0f));
            CHECK(approx(scene.verts[3u].px, 10.0f));
            CHECK(approx(scene.verts[3u].py, 2.0f));
        }
    }

    // 3. inverse(meshNodeWorldTransform) applied in skin matrices when mesh node is translated.
    {
        geai::gltf::GltfScene scene;
        geai::gltf::GltfNode mesh_node;
        mesh_node.name = "SkinnedMesh";
        mesh_node.mesh_idx = 0;
        mesh_node.skin_idx = 0;
        mesh_node.translation[0] = 5.0f;
        scene.nodes.push_back(mesh_node);

        geai::gltf::GltfNode joint;
        joint.name = "Joint0";
        joint.translation[0] = 10.0f;
        scene.nodes.push_back(joint);

        geai::gltf::GltfSkin skin;
        skin.joint_nodes = {1u};
        skin.inverse_bind_matrices = {geai::gltf::detail::mat4_identity()};
        scene.skins.push_back(skin);

        geai::gltf::GltfAnimClip clip;
        clip.duration = 1.0f;
        scene.animations.push_back(clip);

        std::vector<geai::gpu::Mat4> bones;
        CHECK(geai::gltf::evaluate_skin_matrices(scene, 0u, 0u, 0.0f, false, bones) == 1u);
        if (bones.size() == 1u) {
            CHECK(approx(bones[0u].m[12], 5.0f, 1e-4f));  // joint(10) * inv_mesh(-5) = +5
        }
    }
}

}  // namespace

int main() {
    test_roundtrip_packed_u16();
    test_roundtrip_interleaved_u32();
    test_auto_normals_and_sequential_indices();
    test_u8_indices_and_u8_color();
    test_malformed_rejection();
    test_file_roundtrip();
    test_pbr_skinned_animated_scene();
    test_scene_skin_and_animation_validation();
    test_parent_child_hierarchy_propagation();
    test_blend_skin_matrices();
    test_multi_primitive_multi_material_glb();
    test_step_interpolation_missing_target_node_and_oob_indices();
    test_amplification_dos_limits();
    test_core_fixes_pbr_v2_instancing_skin_and_keys();
    return ::test::finish("test_gltf");
}
