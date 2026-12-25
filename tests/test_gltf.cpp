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

}  // namespace

int main() {
    test_roundtrip_packed_u16();
    test_roundtrip_interleaved_u32();
    test_auto_normals_and_sequential_indices();
    test_u8_indices_and_u8_color();
    test_malformed_rejection();
    test_file_roundtrip();
    return ::test::finish("test_gltf");
}
