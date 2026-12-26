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
        CHECK(scene.images[0u].bytes.size() == 16u);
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
    return ::test::finish("test_gltf");
}
