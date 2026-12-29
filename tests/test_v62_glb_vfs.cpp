#include "agent/host_bridge.hpp"
#include "geai/gltf.hpp"
#include "geai/image.hpp"
#include "geai/pak_archive.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #expr "\n"; \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_v62_glb_vfs_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // 1. Build a real PBR + embedded PNG + skinned + animated GLB in memory
    const std::vector<geai::u8> glb_bytes = geai::gltf::build_test_pbr_skinned_glb();
    CHECK(!glb_bytes.empty());

    // 2. Build a 4x4 bright green PNG in memory
    std::vector<geai::u8> rgb24(4u * 4u * 3u, 0u);
    for (geai::usize i = 0u; i < 16u; ++i) {
        rgb24[i * 3u + 0u] = 20u;
        rgb24[i * 3u + 1u] = 240u;
        rgb24[i * 3u + 2u] = 40u;
    }
    const std::vector<geai::u8> png_bytes = geai::observer::encode_png(rgb24.data(), 4u, 4u);
    CHECK(!png_bytes.empty());

    // 3. Pack both into a .gpak archive (neither exists on disk at the virtual path!)
    const fs::path pak_path = tmp_dir / "v62_assets.gpak";
    {
        geai::pak::PakWriter writer;
        CHECK(writer.add_memory("models/hero.glb", glb_bytes.data(), glb_bytes.size()));
        CHECK(writer.add_memory("textures/hero_albedo.png", png_bytes.data(), png_bytes.size()));
        std::string werr;
        CHECK(writer.write_to_file(pak_path.string(), werr));
    }

    // 4. Initialize headless DX11 renderer + ABI v4.4 host context
    geai::gpu::Dx11Renderer renderer;
    geai::gpu::GpuConfig gcfg{};
    gcfg.width = 160u;
    gcfg.height = 120u;
    gcfg.headless = true;
    std::string gpu_err;
    if (!renderer.init(gcfg, gpu_err)) {
        std::cerr << "[SKIP] DX11 init unavailable: " << gpu_err << "\n";
        fs::remove_all(tmp_dir, ec);
        return 0;
    }

    geai::agent::FrameCaptureBuffer capture{};
    capture.asset_root = tmp_dir.string();
    GeaiHostContext ctx{};
    geai::agent::init_host_context(ctx, capture);
    CHECK(ctx.mount_pak != nullptr);
    CHECK(ctx.load_texture_png != nullptr);
    CHECK(ctx.load_glb_scene != nullptr);
    CHECK(ctx.sample_glb_animation != nullptr);

    // 5. Mount .gpak via ABI v4.3 callback (0 = success)
    CHECK(ctx.mount_pak(ctx.render_user, pak_path.string().c_str()) == 0);

    // 6. Load PNG texture from .gpak VFS and verify GPU upload
    const geai::u32 pak_tex = ctx.load_texture_png(ctx.render_user, "textures/hero_albedo.png", 1u);
    CHECK(pak_tex != 0u);
    const geai::u32 gpu_pak_tex = geai::agent::resolve_gpu_texture(renderer, capture, pak_tex);
    CHECK(gpu_pak_tex != 0u);

    // 7. Load full glTF 2.0 scene (PBR + embedded PNG + skin + animation) from .gpak VFS
    GeaiGlbSceneInfo info{};
    const geai::u32 scene_id = ctx.load_glb_scene(ctx.render_user, "models/hero.glb", &info);
    CHECK(scene_id != 0u);
    CHECK(info.mesh_id >= 100u);
    CHECK(info.skinned_mesh_id >= 1u);
    CHECK(info.albedo_tex_id != 0u);
    CHECK(info.bone_count >= 1u);
    CHECK(info.anim_count >= 1u);
    CHECK(std::isfinite(info.bounds_min[0]) && std::isfinite(info.bounds_max[0]));
    CHECK(info.bounds_max[0] > info.bounds_min[0]);

    // Verify embedded PNG texture resolves to a real DX11 texture handle
    const geai::u32 gpu_albedo = geai::agent::resolve_gpu_texture(renderer, capture, info.albedo_tex_id);
    CHECK(gpu_albedo != 0u);

    // 8. Sample skeletal keyframe animation at t=0.0s and t=0.5s
    float bones_t0[64 * 16]{};
    float bones_t1[64 * 16]{};
    const geai::u32 n0 = ctx.sample_glb_animation(ctx.render_user, scene_id, 0u, 0.0f, 1u, bones_t0, 64u);
    const geai::u32 n1 = ctx.sample_glb_animation(ctx.render_user, scene_id, 0u, 0.5f, 1u, bones_t1, 64u);
    CHECK(n0 == info.bone_count);
    CHECK(n1 == info.bone_count);

    bool any_diff = false;
    bool all_finite = true;
    for (geai::u32 i = 0u; i < n0 * 16u; ++i) {
        if (!std::isfinite(bones_t0[i]) || !std::isfinite(bones_t1[i])) {
            all_finite = false;
        }
        if (std::fabs(bones_t0[i] - bones_t1[i]) > 1e-4f) {
            any_diff = true;
        }
    }
    CHECK(all_finite);
    CHECK(any_diff);

    // 9. Emit the loaded skinned mesh and render a frame (shadow pass + PBR + GPU skinning + frustum culling)
    GeaiCamera3D cam{};
    cam.px = 0.0f; cam.py = 0.5f; cam.pz = -3.5f;
    cam.tx = 0.0f; cam.ty = 0.0f; cam.tz = 0.0f;
    cam.ux = 0.0f; cam.uy = 1.0f; cam.uz = 0.0f;
    cam.fov_deg = 55.0f; cam.near_z = 0.1f; cam.far_z = 100.0f;
    ctx.set_camera_3d(ctx.render_user, &cam);

    GeaiSkinnedMesh3DInstance sk_inst{};
    sk_inst.skinned_mesh_id = info.skinned_mesh_id;
    const geai::gpu::Mat4 id = geai::gpu::Mat4::identity();
    std::memcpy(sk_inst.model_mat4, id.m, sizeof(sk_inst.model_mat4));
    sk_inst.bone_matrices_16 = bones_t1;
    sk_inst.bone_count = n1;
    sk_inst.albedo_tex_id = info.albedo_tex_id;
    sk_inst.roughness = info.roughness;
    sk_inst.metallic = info.metallic;
    sk_inst.emissive = 0.5f;
    ctx.emit_mesh_3d_skinned(ctx.render_user, &sk_inst);

    geai::agent::BuiltinMeshCache mesh_cache{};
    geai::agent::render_captured_frame(renderer, capture, mesh_cache, false, 0.5f, true, false);
    std::vector<geai::u8> rgb;
    CHECK(renderer.readback_rgb24(rgb));
    geai::u64 sum = 0u;
    for (geai::u8 v : rgb) sum += v;
    CHECK(sum > 0u);
    CHECK(capture.anomalies == 0u);

    renderer.shutdown();
    fs::remove_all(tmp_dir, ec);

    if (g_failures == 0) {
        std::cout << "[OK] test_v62_glb_vfs: all checks passed\n";
        return 0;
    }
    std::cerr << "[FAILED] test_v62_glb_vfs: " << g_failures << " checks\n";
    return 1;
}
