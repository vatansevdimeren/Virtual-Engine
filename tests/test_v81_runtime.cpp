#include "test_support.hpp"

#include "agent/host_bridge.hpp"

#include <cmath>
#include <filesystem>

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "geai_v81_runtime_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    {
        geai::agent::FrameCaptureBuffer capture{};
        capture.save_dir = (tmp_dir / "saves").string();

        GeaiHostContext ctx{};
        geai::agent::init_host_context(ctx, capture);

        // Verify all 6 new ABI v4.9 callbacks are wired
        CHECK(ctx.physics_3d_add_sphere != nullptr);
        CHECK(ctx.physics_3d_remove_body != nullptr);
        CHECK(ctx.camera_screen_to_ray_3d != nullptr);
        CHECK(ctx.nav_3d_clear != nullptr);
        CHECK(ctx.nav_3d_add_poly != nullptr);
        CHECK(ctx.nav_3d_find_path != nullptr);

        // 1. Dynamic 3D Sphere & Body Removal (ABI v4.9)
        {
            ctx.physics_3d_clear(ctx.render_user);
            // Static floor box at y in [-1, 0]
            (void)ctx.physics_3d_add_box(ctx.render_user, -10.0f, -1.0f, -10.0f, 10.0f, 0.0f, 10.0f, 1u);
            // Dynamic sphere starting at y = 5.0
            const geai::u32 sphere_id = ctx.physics_3d_add_sphere(
                ctx.render_user, 0.0f, 5.0f, 0.0f, 0.5f, 1.0f, 1u);
            CHECK(sphere_id != 0xFFFFFFFFu);

            for (int step_i = 0; step_i < 30; ++step_i) {
                ctx.physics_3d_step(ctx.render_user, 1.0f / 60.0f, -9.81f);
            }

            float px = 0.0f, py = 0.0f, pz = 0.0f;
            CHECK(ctx.physics_3d_get_body_pos(ctx.render_user, sphere_id, &px, &py, &pz) == 1);
            CHECK(py < 4.5f);  // fell under gravity

            // Removing a valid body returns 1; removing it again returns 0
            CHECK(ctx.physics_3d_remove_body(ctx.render_user, sphere_id) == 1);
            CHECK(ctx.physics_3d_remove_body(ctx.render_user, sphere_id) == 0);
        }

        // 2. 3D Screen-to-Ray Picking (ABI v4.9)
        {
            capture.camera_3d.pos = {0.0f, 2.0f, -10.0f};
            capture.camera_3d.target = {0.0f, 2.0f, 0.0f};
            capture.camera_3d.up = {0.0f, 1.0f, 0.0f};
            capture.camera_3d.fov_deg = 60.0f;
            capture.camera_3d.near_z = 0.1f;
            capture.camera_3d.far_z = 500.0f;
            capture.has_camera_3d = true;

            float ox = 0.0f, oy = 0.0f, oz = 0.0f;
            float dx = 0.0f, dy = 0.0f, dz = 0.0f;
            const int ok = ctx.camera_screen_to_ray_3d(
                ctx.render_user, 320.0f, 180.0f, &ox, &oy, &oz, &dx, &dy, &dz);
            CHECK(ok == 1);
            CHECK(std::fabs(oz - (-10.0f)) < 1e-3f);
            CHECK(dz > 0.99f);
            CHECK(std::fabs(dx) < 0.01f);
            CHECK(std::fabs(dy) < 0.01f);
        }

        // 3. 3D NavMesh Clear, Add Poly & Pathfinding (ABI v4.9)
        {
            ctx.nav_3d_clear(ctx.render_user);

            // Two adjacent 3D convex quads forming a corridor: z=[0..10] and z=[10..20]
            const float quad_a[12] = {
                -2.0f, 0.0f,  0.0f,
                 2.0f, 0.0f,  0.0f,
                 2.0f, 0.0f, 10.0f,
                -2.0f, 0.0f, 10.0f
            };
            const float quad_b[12] = {
                -2.0f, 0.0f, 10.0f,
                 2.0f, 0.0f, 10.0f,
                 2.0f, 0.0f, 20.0f,
                -2.0f, 0.0f, 20.0f
            };
            const geai::u32 poly_a = ctx.nav_3d_add_poly(ctx.render_user, quad_a, 4u);
            const geai::u32 poly_b = ctx.nav_3d_add_poly(ctx.render_user, quad_b, 4u);
            CHECK(poly_a != 0xFFFFFFFFu);
            CHECK(poly_b != 0xFFFFFFFFu);

            float path_xyz[32 * 3]{};
            const geai::u32 count = ctx.nav_3d_find_path(
                ctx.render_user, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 19.0f, path_xyz, 32u);
            CHECK(count >= 2u);
            if (count >= 2u) {
                const geai::u32 last = (count - 1u) * 3u;
                CHECK(std::fabs(path_xyz[last + 0u] - 0.0f) < 0.5f);
                CHECK(std::fabs(path_xyz[last + 1u] - 0.0f) < 0.5f);
                CHECK(std::fabs(path_xyz[last + 2u] - 19.0f) < 0.5f);
            }
        }

        CHECK(capture.anomalies == 0u);

        // 4. Structured Error Diagnostics (ABI v4.10)
        {
            CHECK(ctx.get_last_error != nullptr);
            capture.last_error.clear();
            CHECK(std::string(ctx.get_last_error(ctx.render_user)).empty());
            // Trigger invalid dynamic box (negative mass) and confirm diagnostic string is populated
            const geai::u32 bad_id = ctx.physics_3d_add_dynamic_box(
                ctx.render_user, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1u);
            CHECK(bad_id == 0xFFFFFFFFu);
            CHECK(!std::string(ctx.get_last_error(ctx.render_user)).empty());
        }

        // 5. Texture Path Cache: separate pixel_art flag & do not cache failed GPU decodes (v9.1.0)
        {
            const geai::u32 id_linear = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 0u);
            const geai::u32 id_linear_dup = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 0u);
            const geai::u32 id_pixel = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 1u);
            CHECK(id_linear != 0u);
            CHECK(id_linear_dup == id_linear);
            CHECK(id_pixel != 0u);
            CHECK(id_pixel != id_linear);

            // Simulate a failed GPU decode for id_pixel; subsequent load must retry with a fresh slot
            capture.textures[id_pixel - 1u].attempted = true;
            capture.textures[id_pixel - 1u].gpu_id = 0u;
            const geai::u32 id_pixel_retry = ctx.load_texture_png(ctx.render_user, "assets/hero.png", 1u);
            CHECK(id_pixel_retry != 0u);
            CHECK(id_pixel_retry != id_pixel);
        }

        // 6. cb_set_music_state preserves explicit music bus volume (v9.1.0)
        {
            ctx.set_audio_bus_volume(ctx.render_user, 1u, 0.35f);
            ctx.set_music_state(ctx.render_user, 2u, 1.0f);
            CHECK(std::fabs(capture.wav_mixer.bus_volume(1u) - 0.35f) < 1e-4f);
            ctx.set_music_state(ctx.render_user, 0xFFFFFFFFu, 0.0f);
            CHECK(std::fabs(capture.wav_mixer.bus_volume(1u) - 0.35f) < 1e-4f);
        }
    }

    fs::remove_all(tmp_dir, ec);
    return ::test::finish("test_v81_runtime");
}
