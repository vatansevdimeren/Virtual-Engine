#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/memory.hpp"
#include "geai/particles.hpp"
#include "geai/physics3d.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace {

using namespace geai;
using namespace geai::physics3d;
using namespace geai::particles;

constexpr f32 kPi = 3.14159265358979323846f;

bool approx(f32 a, f32 b, f32 eps = 1e-3f) noexcept {
    return std::fabs(a - b) <= eps;
}

bool approx_vec3(Vec3 a, Vec3 b, f32 eps = 1e-3f) noexcept {
    return approx(a.x, b.x, eps) && approx(a.y, b.y, eps) && approx(a.z, b.z, eps);
}

// 1. 3D Math primitives (Vec3, Quat, AABB3, Sphere, Capsule)
void test_math_primitives() {
    constexpr Vec3 a{1.0f, 2.0f, 3.0f};
    constexpr Vec3 b{4.0f, 5.0f, 6.0f};
    constexpr Vec3 sum = a + b;
    constexpr Vec3 diff = b - a;
    constexpr f32 d = a.dot(b);
    constexpr Vec3 c = Vec3{1.0f, 0.0f, 0.0f}.cross(Vec3{0.0f, 1.0f, 0.0f});
    static_assert(sum.x == 5.0f && sum.y == 7.0f && sum.z == 9.0f);
    static_assert(diff.x == 3.0f && diff.y == 3.0f && diff.z == 3.0f);
    static_assert(d == 32.0f);
    static_assert(c.x == 0.0f && c.y == 0.0f && c.z == 1.0f);

    CHECK(approx(Vec3{3.0f, 4.0f, 0.0f}.length(), 5.0f, 1e-5f));
    CHECK(approx_vec3(Vec3{0.0f, 5.0f, 0.0f}.normalized(), Vec3{0.0f, 1.0f, 0.0f}, 1e-5f));

    // Quaternion 90-degree rotation around Y maps +X to -Z.
    const Quat q90 = Quat::from_axis_angle(Vec3{0.0f, 1.0f, 0.0f}, kPi * 0.5f);
    const Vec3 rotated = q90.rotate_vec(Vec3{1.0f, 0.0f, 0.0f});
    CHECK(approx_vec3(rotated, Vec3{0.0f, 0.0f, -1.0f}, 1e-4f));

    // Composition: two 90-degree rotations == 180 degrees (+X -> -X).
    const Quat q180 = Quat::multiply(q90, q90);
    CHECK(approx_vec3(q180.rotate_vec(Vec3{1.0f, 0.0f, 0.0f}), Vec3{-1.0f, 0.0f, 0.0f}, 1e-4f));

    // Slerp halfway between identity and 90 degrees around Y == 45 degrees.
    const Quat q45 = Quat::slerp(Quat::identity(), q90, 0.5f);
    const f32 inv_sqrt2 = 0.70710678f;
    CHECK(approx_vec3(q45.rotate_vec(Vec3{1.0f, 0.0f, 0.0f}), Vec3{inv_sqrt2, 0.0f, -inv_sqrt2}, 1e-4f));

    // AABB3 overlaps & contains
    constexpr AABB3 box_a = AABB3::from_center_extents({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
    constexpr AABB3 box_b = AABB3::from_center_extents({1.5f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
    constexpr AABB3 box_c = AABB3::from_center_extents({5.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
    static_assert(box_a.overlaps(box_b));
    static_assert(!box_a.overlaps(box_c));
    static_assert(box_a.contains({0.5f, -0.5f, 0.5f}));
    static_assert(!box_a.contains({1.5f, 0.0f, 0.0f}));

    // Capsule bounds check
    constexpr Capsule cap{{0.0f, 2.0f, 0.0f}, 0.4f, 1.8f};
    CHECK(approx(cap.half_segment(), 0.5f, 1e-5f));
    CHECK(approx(cap.bounds().min.y, 1.1f, 1e-5f));
    CHECK(approx(cap.bounds().max.y, 2.9f, 1e-5f));
}

// 2. 3D gravity + ground landing
void test_gravity_and_ground_landing() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(64u, arena));

    // Static ground slab: top surface at y = 0.0
    BodyDesc3D ground{};
    ground.pos = {0.0f, -0.5f, 0.0f};
    ground.half_extents = {20.0f, 0.5f, 20.0f};
    ground.shape = ShapeType::AABB;
    ground.is_static = 1u;
    ground.restitution = 0.0f;
    const u32 ground_id = world.add_body(ground);
    CHECK(ground_id != kInvalidBody);

    // Dynamic crate falling from y = 3.0 with half_extent y = 0.5 -> settles at y = 0.5
    BodyDesc3D crate{};
    crate.pos = {0.0f, 3.0f, 0.0f};
    crate.half_extents = {0.5f, 0.5f, 0.5f};
    crate.shape = ShapeType::AABB;
    crate.inv_mass = 1.0f;
    crate.restitution = 0.0f;
    const u32 crate_id = world.add_body(crate);
    CHECK(crate_id != kInvalidBody);

    // Dynamic capsule falling from y = 4.0 (radius=0.4, height=1.8 -> half_y=0.9 -> settles at y=0.9)
    BodyDesc3D cap{};
    cap.pos = {3.0f, 4.0f, 0.0f};
    cap.radius = 0.4f;
    cap.height = 1.8f;
    cap.shape = ShapeType::Capsule;
    cap.inv_mass = 1.0f;
    cap.restitution = 0.0f;
    const u32 cap_id = world.add_body(cap);
    CHECK(cap_id != kInvalidBody);

    Contact3D contacts[32]{};
    const f32 dt = 1.0f / 60.0f;
    const Vec3 gravity{0.0f, -9.81f, 0.0f};

    bool saw_ground_contact = false;
    for (u32 tick = 0u; tick < 180u; ++tick) {
        const u32 n = world.step(scratch, dt, gravity, contacts, 32u);
        CHECK(scratch.used_bytes() == 0u);
        for (u32 i = 0u; i < n; ++i) {
            CHECK(contacts[i].body_a < contacts[i].body_b);
            if (contacts[i].body_a == ground_id && contacts[i].body_b == crate_id) {
                saw_ground_contact = true;
            }
        }
    }

    CHECK(saw_ground_contact);
    CHECK(approx(world.position(crate_id).y, 0.5f, 0.05f));
    CHECK(std::fabs(world.velocity(crate_id).y) < 0.25f);
    CHECK(approx(world.position(cap_id).y, 0.9f, 0.05f));
    CHECK(std::fabs(world.velocity(cap_id).y) < 0.25f);

    scratch.shutdown();
    arena.shutdown();
}

// 3. Dynamic sphere / AABB bounce
void test_dynamic_sphere_aabb_bounce() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(32u, arena));

    BodyDesc3D floor{};
    floor.pos = {0.0f, -0.5f, 0.0f};
    floor.half_extents = {10.0f, 0.5f, 10.0f};
    floor.shape = ShapeType::AABB;
    floor.is_static = 1u;
    floor.restitution = 0.85f;
    (void)world.add_body(floor);

    BodyDesc3D ball{};
    ball.pos = {0.0f, 2.0f, 0.0f};
    ball.radius = 0.5f;
    ball.shape = ShapeType::Sphere;
    ball.inv_mass = 1.0f;
    ball.restitution = 0.85f;
    const u32 ball_id = world.add_body(ball);

    Contact3D contacts[16]{};
    const f32 dt = 1.0f / 60.0f;
    const Vec3 gravity{0.0f, -9.81f, 0.0f};

    bool bounced_up = false;
    f32 max_vel_y_after_hit = 0.0f;
    bool hit_floor = false;
    for (u32 tick = 0u; tick < 90u; ++tick) {
        const u32 n = world.step(scratch, dt, gravity, contacts, 16u);
        if (n > 0u) {
            hit_floor = true;
            CHECK(contacts[0].impulse > 0.0f);
        }
        if (hit_floor) {
            const f32 vy = world.velocity(ball_id).y;
            if (vy > max_vel_y_after_hit) {
                max_vel_y_after_hit = vy;
            }
            if (vy > 2.0f) {
                bounced_up = true;
            }
        }
    }

    CHECK(hit_floor);
    CHECK(bounced_up);
    CHECK(max_vel_y_after_hit > 3.0f);

    scratch.shutdown();
    arena.shutdown();
}

// 4. Raycast hit + miss + ignore_body + layer_mask
void test_raycast() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(32u, arena));

    BodyDesc3D box{};
    box.pos = {0.0f, 0.0f, 5.0f};
    box.half_extents = {1.0f, 1.0f, 1.0f};
    box.shape = ShapeType::AABB;
    box.layer_mask = 0x1u;
    const u32 box_id = world.add_body(box);

    BodyDesc3D sph{};
    sph.pos = {0.0f, 0.0f, 10.0f};
    sph.radius = 1.0f;
    sph.shape = ShapeType::Sphere;
    sph.layer_mask = 0x2u;
    const u32 sph_id = world.add_body(sph);

    BodyDesc3D cap{};
    cap.pos = {4.0f, 0.0f, 5.0f};
    cap.radius = 0.5f;
    cap.height = 2.0f;
    cap.shape = ShapeType::Capsule;
    cap.layer_mask = 0x4u;
    const u32 cap_id = world.add_body(cap);

    // Hit nearer AABB at z = 4.0
    const RaycastHit3D h1 = world.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 20.0f);
    CHECK(h1.hit);
    CHECK(h1.body == box_id);
    CHECK(approx(h1.distance, 4.0f, 1e-3f));
    CHECK(approx_vec3(h1.normal, {0.0f, 0.0f, -1.0f}, 1e-3f));

    // Ignore nearer AABB -> hits Sphere at z = 9.0
    const RaycastHit3D h2 =
        world.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 20.0f, 0xFFFFFFFFu, box_id);
    CHECK(h2.hit);
    CHECK(h2.body == sph_id);
    CHECK(approx(h2.distance, 9.0f, 1e-3f));
    CHECK(approx_vec3(h2.normal, {0.0f, 0.0f, -1.0f}, 1e-3f));

    // Layer mask filtering -> only layer 0x2 hits Sphere directly
    const RaycastHit3D h3 = world.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 20.0f, 0x2u);
    CHECK(h3.hit);
    CHECK(h3.body == sph_id);

    // Hit Capsule
    const RaycastHit3D h4 = world.raycast({4.0f, 0.25f, 0.0f}, {0.0f, 0.0f, 1.0f}, 20.0f);
    CHECK(h4.hit);
    CHECK(h4.body == cap_id);
    CHECK(approx(h4.distance, 4.5f, 1e-3f));

    // Miss (ray pointing away / out of range)
    const RaycastHit3D miss_dir = world.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 20.0f);
    CHECK(!miss_dir.hit);
    CHECK(miss_dir.body == kInvalidBody);

    const RaycastHit3D miss_dist = world.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 2.0f);
    CHECK(!miss_dist.hit);

    arena.shutdown();
}

// 5. move_and_slide wall sliding & grounded detection
void test_move_and_slide() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(32u, arena));

    // Floor: top at y = 0.0
    BodyDesc3D floor{};
    floor.pos = {0.0f, -0.5f, 0.0f};
    floor.half_extents = {20.0f, 0.5f, 20.0f};
    floor.shape = ShapeType::AABB;
    floor.is_static = 1u;
    (void)world.add_body(floor);

    // Vertical wall at x = 2.0 (min.x = 1.5, max.x = 2.5)
    BodyDesc3D wall{};
    wall.pos = {2.0f, 2.0f, 0.0f};
    wall.half_extents = {0.5f, 2.0f, 10.0f};
    wall.shape = ShapeType::AABB;
    wall.is_static = 1u;
    (void)world.add_body(wall);

    // Character capsule standing on floor (radius = 0.4, height = 1.8 -> center y = 0.9)
    BodyDesc3D player{};
    player.pos = {0.0f, 0.91f, 0.0f};
    player.radius = 0.4f;
    player.height = 1.8f;
    player.shape = ShapeType::Capsule;
    player.inv_mass = 1.0f;
    const u32 player_id = world.add_body(player);

    const f32 dt = 1.0f / 60.0f;
    MoveSlideResult res{};
    // Move diagonally into the wall (+X and +Z) with gentle downward gravity.
    for (u32 tick = 0u; tick < 60u; ++tick) {
        res = world.move_and_slide(player_id, {6.0f, -2.0f, 4.0f}, dt, 0.7f, 0.35f);
    }

    // Should be grounded on the floor, blocked at x <= 1.1 (wall min.x 1.5 - radius 0.4),
    // and sliding cleanly forward along +Z!
    CHECK(res.grounded);
    CHECK(approx_vec3(res.ground_normal, {0.0f, 1.0f, 0.0f}, 1e-2f));
    CHECK(res.pos.x <= 1.15f);
    CHECK(res.pos.x >= 0.95f);
    CHECK(res.pos.z > 3.5f);
    CHECK(approx(res.pos.y, 0.9f, 0.05f));

    arena.shutdown();
}

// 6. Bit-exact 3D determinism hash
void test_physics3d_determinism() {
    auto run_sim = []() -> u64 {
        memory::LinearArena arena;
        CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));
        memory::FrameStackAllocator scratch;
        CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

        PhysicsWorld3D world;
        CHECK(world.init(64u, arena));

        BodyDesc3D floor{};
        floor.pos = {0.0f, -0.5f, 0.0f};
        floor.half_extents = {20.0f, 0.5f, 20.0f};
        floor.is_static = 1u;
        (void)world.add_body(floor);

        PCG32 rng(0xC0FFEE12345678ULL);
        for (u32 i = 0u; i < 12u; ++i) {
            BodyDesc3D b{};
            b.pos = {rng.range_f32(-3.0f, 3.0f), rng.range_f32(1.0f, 6.0f), rng.range_f32(-3.0f, 3.0f)};
            b.vel = {rng.range_f32(-2.0f, 2.0f), 0.0f, rng.range_f32(-2.0f, 2.0f)};
            b.shape = static_cast<ShapeType>(i % 3u);
            b.half_extents = {0.4f, 0.4f, 0.4f};
            b.radius = 0.4f;
            b.height = 1.2f;
            b.restitution = 0.4f;
            b.friction = 0.5f;
            (void)world.add_body(b);
        }

        // Test remove & reuse determinism
        world.remove_body(3u);
        CHECK(!world.is_active(3u));
        BodyDesc3D replacement{};
        replacement.pos = {0.0f, 4.0f, 0.0f};
        replacement.shape = ShapeType::Sphere;
        replacement.radius = 0.5f;
        const u32 reused_id = world.add_body(replacement);
        CHECK(reused_id == 3u);
        CHECK(world.is_active(3u));

        Contact3D contacts[64]{};
        for (u32 tick = 0u; tick < 120u; ++tick) {
            (void)world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, contacts, 64u);
        }
        const u64 h = world.state_hash();

        scratch.shutdown();
        arena.shutdown();
        return h;
    };

    const u64 h1 = run_sim();
    const u64 h2 = run_sim();
    CHECK(h1 != 0u);
    CHECK(h1 == h2);
}

// 7. StaticParticlePool<256> emission, expiration, interpolation, determinism
void test_particle_pool() {
    static_assert(std::is_trivially_copyable_v<StaticParticlePool<256>>,
                  "StaticParticlePool<256> must be trivially copyable");

    StaticParticlePool<256> pool{};
    CHECK(is_aligned(pool.px, 64u));
    CHECK(is_aligned(pool.py, 64u));
    CHECK(is_aligned(pool.pz, 64u));
    CHECK(is_aligned(pool.r, 64u));
    CHECK(pool.count() == 0u);

    PCG32 rng(0x1337BEEFu);

    // Emit 1 particle with exact deterministic parameters to verify color & size interpolation.
    EmitterDesc interp_desc{};
    interp_desc.px = 1.0f;
    interp_desc.py = 2.0f;
    interp_desc.pz = 3.0f;
    interp_desc.vx_min = 2.0f;
    interp_desc.vx_max = 2.0f;
    interp_desc.vy_min = 0.0f;
    interp_desc.vy_max = 0.0f;
    interp_desc.vz_min = 0.0f;
    interp_desc.vz_max = 0.0f;
    interp_desc.ax = 0.0f;
    interp_desc.ay = -4.0f;
    interp_desc.az = 0.0f;
    interp_desc.life_min = 1.0f;
    interp_desc.life_max = 1.0f;
    interp_desc.size_start = 1.0f;
    interp_desc.size_end = 3.0f;
    interp_desc.r0 = 1.0f;
    interp_desc.g0 = 0.0f;
    interp_desc.b0 = 0.0f;
    interp_desc.a0 = 1.0f;
    interp_desc.r1 = 0.0f;
    interp_desc.g1 = 1.0f;
    interp_desc.b1 = 0.5f;
    interp_desc.a1 = 0.0f;
    interp_desc.count = 1u;
    interp_desc.texture_id = 7u;
    interp_desc.additive = 1u;

    CHECK(pool.emit(interp_desc, rng) == 1u);
    CHECK(pool.count() == 1u);

    // Step halfway through lifetime (t = 0.5).
    pool.step(0.5f, 0.0f);
    CHECK(pool.count() == 1u);
    CHECK(approx(pool.px[0], 2.0f, 1e-4f));
    CHECK(approx(pool.vy[0], -2.0f, 1e-4f));
    CHECK(approx(pool.py[0], 1.0f, 1e-4f));
    CHECK(approx(pool.size[0], 2.0f, 1e-4f));
    CHECK(approx(pool.r[0], 0.5f, 1e-4f));
    CHECK(approx(pool.g[0], 0.5f, 1e-4f));
    CHECK(approx(pool.b[0], 0.25f, 1e-4f));
    CHECK(approx(pool.a[0], 0.5f, 1e-4f));
    CHECK(pool.texture_id[0] == 7u);
    CHECK(pool.additive[0] == 1u);

    // Step past expiration -> swap-and-pop leaves 0 particles.
    pool.step(0.6f, 0.0f);
    CHECK(pool.count() == 0u);

    // Capacity clamping & mixed-life swap-and-pop
    EmitterDesc short_desc = interp_desc;
    short_desc.life_min = 0.2f;
    short_desc.life_max = 0.2f;
    short_desc.count = 100u;

    EmitterDesc long_desc = interp_desc;
    long_desc.life_min = 1.0f;
    long_desc.life_max = 1.0f;
    long_desc.count = 200u;

    CHECK(pool.emit(short_desc, rng) == 100u);
    CHECK(pool.emit(long_desc, rng) == 156u);  // Clamped to MaxParticles (256)
    CHECK(pool.count() == 256u);

    pool.step(0.3f, 0.1f);
    CHECK(pool.count() == 156u);

    pool.clear();
    CHECK(pool.count() == 0u);

    // Bit-exact determinism across two pools
    auto run_particles = []() -> u64 {
        StaticParticlePool<256> p{};
        PCG32 prng(0xDEADBEEF42ULL);
        EmitterDesc d{};
        d.vx_min = -5.0f;
        d.vx_max = 5.0f;
        d.vy_min = 1.0f;
        d.vy_max = 8.0f;
        d.vz_min = -5.0f;
        d.vz_max = 5.0f;
        d.ay = -9.81f;
        d.life_min = 0.25f;
        d.life_max = 1.25f;
        d.size_start = 0.5f;
        d.size_end = 0.05f;
        d.count = 32u;

        for (u32 tick = 0u; tick < 60u; ++tick) {
            if (tick % 5u == 0u) {
                (void)p.emit(d, prng);
            }
            p.step(1.0f / 60.0f, 0.25f);
        }
        return p.state_hash();
    };

    const u64 ph1 = run_particles();
    const u64 ph2 = run_particles();
    CHECK(ph1 != 0u);
    CHECK(ph1 == ph2);
}

// 8. Regression tests: ray_vs_capsule inside cylinder, move_and_slide non-finite/huge vel, thin slab capsule AABB
void test_physics3d_regressions() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(32u, arena));

    // (a) ray_vs_capsule when origin starts inside cylinder body
    BodyDesc3D cap{};
    cap.pos = {0.0f, 0.0f, 0.0f};
    cap.radius = 0.5f;
    cap.height = 2.0f;  // half_segment = 0.5 -> cylinder y in [-0.5, 0.5]
    cap.shape = ShapeType::Capsule;
    const u32 cap_id = world.add_body(cap);

    // Off-axis inside cylinder body
    const RaycastHit3D inside_off = world.raycast({0.2f, 0.1f, 0.0f}, {1.0f, 0.0f, 0.0f}, 10.0f);
    CHECK(inside_off.hit);
    CHECK(inside_off.body == cap_id);
    CHECK(approx(inside_off.distance, 0.0f, 1e-5f));
    CHECK(approx_vec3(inside_off.normal, {1.0f, 0.0f, 0.0f}, 1e-4f));

    // On central axis inside cylinder body -> falls back to -dir
    const RaycastHit3D inside_axis = world.raycast({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 10.0f);
    CHECK(inside_axis.hit);
    CHECK(inside_axis.body == cap_id);
    CHECK(approx(inside_axis.distance, 0.0f, 1e-5f));
    CHECK(approx_vec3(inside_axis.normal, {0.0f, 0.0f, -1.0f}, 1e-4f));

    // (b) move_and_slide non-finite dt and extreme velocity clamping
    const Vec3 before_pos = world.position(cap_id);
    const MoveSlideResult nan_dt = world.move_and_slide(cap_id, {5.0f, 0.0f, 0.0f},
                                                        std::numeric_limits<f32>::quiet_NaN());
    CHECK(approx_vec3(nan_dt.pos, before_pos, 1e-5f));
    const MoveSlideResult inf_dt = world.move_and_slide(cap_id, {5.0f, 0.0f, 0.0f},
                                                        std::numeric_limits<f32>::infinity());
    CHECK(approx_vec3(inf_dt.pos, before_pos, 1e-5f));
    const MoveSlideResult huge_vel = world.move_and_slide(cap_id, {1e12f, 0.0f, 0.0f}, 1.0f / 60.0f);
    CHECK(std::isfinite(huge_vel.pos.x));
    CHECK(std::isfinite(huge_vel.pos.y));
    CHECK(std::isfinite(huge_vel.pos.z));

    // (c) collide_capsule_aabb thin AABB slab pushes upper capsule UP, lower capsule DOWN
    PhysicsWorld3D slab_world;
    CHECK(slab_world.init(16u, arena));

    BodyDesc3D thin_floor{};
    thin_floor.pos = {0.0f, 0.0f, 0.0f};
    thin_floor.half_extents = {10.0f, 0.05f, 10.0f};  // y in [-0.05, 0.05]
    thin_floor.shape = ShapeType::AABB;
    thin_floor.is_static = 1u;
    (void)slab_world.add_body(thin_floor);

    BodyDesc3D upper_cap{};
    upper_cap.pos = {0.0f, 0.25f, 0.0f};  // seg_lo = -0.25 <= -0.05, seg_hi = 0.75 >= 0.05
    upper_cap.radius = 0.4f;
    upper_cap.height = 1.8f;
    upper_cap.shape = ShapeType::Capsule;
    upper_cap.inv_mass = 1.0f;
    const u32 upper_id = slab_world.add_body(upper_cap);

    const MoveSlideResult up_res = slab_world.move_and_slide(upper_id, {0.0f, -0.1f, 0.0f}, 1.0f / 60.0f);
    CHECK(up_res.pos.y > 0.25f);
    CHECK(up_res.grounded);

    BodyDesc3D lower_cap{};
    lower_cap.pos = {3.0f, -0.25f, 0.0f};  // center below box_cy, spanning slab
    lower_cap.radius = 0.4f;
    lower_cap.height = 1.8f;
    lower_cap.shape = ShapeType::Capsule;
    lower_cap.inv_mass = 1.0f;
    const u32 lower_id = slab_world.add_body(lower_cap);

    const MoveSlideResult down_res = slab_world.move_and_slide(lower_id, {0.0f, 0.1f, 0.0f}, 1.0f / 60.0f);
    CHECK(down_res.pos.y < -0.25f);

    // (d) NaN/Inf rejection in step() and raycast(), interior ray_vs_aabb normal,
    //     capsule-vs-AABB spanning Y outside XZ footprint, and BodyHandle3D generations.
    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(128ULL * 1024ULL, memory::MEM_PHYSICS));
    Contact3D contacts[16]{};
    const u64 pre_nan_hash = slab_world.state_hash();
    CHECK(slab_world.step(scratch, std::numeric_limits<f32>::quiet_NaN(), {0.0f, -9.81f, 0.0f}, contacts, 16u) == 0u);
    CHECK(slab_world.step(scratch, 1.0f / 60.0f, {0.0f, std::numeric_limits<f32>::infinity(), 0.0f}, contacts, 16u) == 0u);
    CHECK(slab_world.state_hash() == pre_nan_hash);

    CHECK(!slab_world.raycast({std::numeric_limits<f32>::quiet_NaN(), 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 10.0f).hit);
    CHECK(!slab_world.raycast({0.0f, 0.0f, 0.0f}, {std::numeric_limits<f32>::infinity(), 0.0f, 0.0f}, 10.0f).hit);
    CHECK(!slab_world.raycast({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, std::numeric_limits<f32>::quiet_NaN()).hit);

    // Ray origin inside unit AABB [0..2, 0..2, 0..2] near +X face (1.8, 1.0, 1.0) -> normal (+1, 0, 0).
    PhysicsWorld3D ray_world;
    CHECK(ray_world.init(8u, arena));
    BodyDesc3D box{};
    box.pos = {1.0f, 1.0f, 1.0f};
    box.half_extents = {1.0f, 1.0f, 1.0f};
    box.shape = ShapeType::AABB;
    box.is_static = 1u;
    const BodyHandle3D box_h = ray_world.add_body_handle(box);
    CHECK(ray_world.is_handle_active(box_h));
    const RaycastHit3D interior_hit = ray_world.raycast({1.8f, 1.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}, 10.0f);
    CHECK(interior_hit.hit);
    CHECK(interior_hit.body == box_h.index);
    CHECK(approx_vec3(interior_hit.normal, {1.0f, 0.0f, 0.0f}, 1e-4f));

    // Generational stale-handle rejection after slot reuse.
    CHECK(ray_world.remove_body_handle(box_h));
    CHECK(!ray_world.is_handle_active(box_h));
    const BodyHandle3D box_h2 = ray_world.add_body_handle(box);
    CHECK(box_h2.index == box_h.index);
    CHECK(box_h2.generation != box_h.generation);
    CHECK(ray_world.is_handle_active(box_h2));
    CHECK(!ray_world.is_handle_active(box_h));
    CHECK(!ray_world.remove_body_handle(box_h));
    CHECK(ray_world.is_handle_active(box_h2));

    // Capsule outside XZ footprint whose segment spans thin slab Y pushes outward in XZ.
    PhysicsWorld3D side_world;
    CHECK(side_world.init(8u, arena));
    BodyDesc3D pillar{};
    pillar.pos = {0.0f, 0.0f, 0.0f};
    pillar.half_extents = {1.0f, 0.1f, 1.0f};
    pillar.shape = ShapeType::AABB;
    pillar.is_static = 1u;
    (void)side_world.add_body(pillar);

    BodyDesc3D side_cap{};
    side_cap.pos = {1.2f, 0.0f, 0.0f};  // Outside x=1.0 by 0.2, radius=0.4 overlaps by 0.2
    side_cap.radius = 0.4f;
    side_cap.height = 1.8f;
    side_cap.shape = ShapeType::Capsule;
    side_cap.inv_mass = 1.0f;
    const u32 side_id = side_world.add_body(side_cap);
    const MoveSlideResult side_res = side_world.move_and_slide(side_id, {-0.05f, 0.0f, 0.0f}, 1.0f / 60.0f);
    CHECK(side_res.pos.x > 1.35f);

    // Restitution applied only on iteration 0 & friction clamped: bouncing ball stays bounded and deterministic.
    PhysicsWorld3D bounce_world;
    CHECK(bounce_world.init(8u, arena));
    BodyDesc3D floor_b{};
    floor_b.pos = {0.0f, -0.5f, 0.0f};
    floor_b.half_extents = {10.0f, 0.5f, 10.0f};
    floor_b.shape = ShapeType::AABB;
    floor_b.is_static = 1u;
    floor_b.restitution = 0.8f;
    floor_b.friction = 0.5f;
    (void)bounce_world.add_body(floor_b);
    BodyDesc3D ball{};
    ball.pos = {0.0f, 1.0f, 0.0f};
    ball.vel = {2.0f, -5.0f, 0.0f};
    ball.radius = 0.5f;
    ball.shape = ShapeType::Sphere;
    ball.inv_mass = 1.0f;
    ball.restitution = 0.8f;
    ball.friction = 0.5f;
    const u32 ball_id = bounce_world.add_body(ball);
    f32 max_vy = -100.0f;
    for (u32 tick = 0u; tick < 30u; ++tick) {
        (void)bounce_world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, contacts, 16u);
        max_vy = std::max(max_vy, bounce_world.velocity(ball_id).y);
    }
    CHECK(max_vy > 1.0f && max_vy < 6.0f);
    CHECK(std::fabs(bounce_world.velocity(ball_id).x) < 2.0f);

    scratch.shutdown();
    arena.shutdown();
}

void test_3d_box_stack_stability() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(16u, arena));

    BodyDesc3D floor{};
    floor.pos = {0.0f, -0.5f, 0.0f};
    floor.half_extents = {10.0f, 0.5f, 10.0f};
    floor.shape = ShapeType::AABB;
    floor.is_static = 1u;
    floor.friction = 0.7f;
    floor.restitution = 0.05f;
    CHECK(world.add_body(floor) != kInvalidBody);

    u32 boxes[4]{};
    for (u32 i = 0u; i < 4u; ++i) {
        BodyDesc3D b{};
        b.pos = {0.0f, 0.5f + static_cast<f32>(i), 0.0f};
        b.half_extents = {0.5f, 0.5f, 0.5f};
        b.shape = ShapeType::AABB;
        b.inv_mass = 1.0f / 4.0f;
        b.friction = 0.7f;
        b.restitution = 0.05f;
        boxes[i] = world.add_body(b);
        CHECK(boxes[i] != kInvalidBody);
    }

    Contact3D contacts[32]{};
    for (u32 tick = 0u; tick < 180u; ++tick) {
        (void)world.step(scratch, 1.0f / 120.0f, {0.0f, -9.81f, 0.0f}, contacts, 32u);
        (void)world.step(scratch, 1.0f / 120.0f, {0.0f, -9.81f, 0.0f}, contacts, 32u);
    }

    for (u32 i = 0u; i < 4u; ++i) {
        const Vec3 p = world.position(boxes[i]);
        CHECK(std::fabs(p.x) < 0.08f);
        CHECK(std::fabs(p.z) < 0.08f);
        CHECK(approx(p.y, 0.5f + static_cast<f32>(i), 0.08f));
        CHECK(world.velocity(boxes[i]).length_sq() < 0.25f);
    }

    scratch.shutdown();
    arena.shutdown();
}

void test_3d_fast_sphere_ccd_no_tunnel() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));

    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(16u, arena));

    BodyDesc3D wall{};
    wall.pos = {2.0f, 1.0f, 0.0f};
    wall.half_extents = {0.2f, 3.0f, 3.0f};
    wall.shape = ShapeType::AABB;
    wall.is_static = 1u;
    wall.restitution = 0.1f;
    CHECK(world.add_body(wall) != kInvalidBody);

    BodyDesc3D ball{};
    ball.pos = {0.0f, 1.0f, 0.0f};
    ball.vel = {60.0f, 0.0f, 0.0f};
    ball.radius = 0.4f;
    ball.shape = ShapeType::Sphere;
    ball.inv_mass = 1.0f;
    ball.restitution = 0.1f;
    const u32 ball_id = world.add_body(ball);
    CHECK(ball_id != kInvalidBody);

    Contact3D contacts[16]{};
    bool hit = false;
    for (u32 tick = 0u; tick < 10u; ++tick) {
        if (world.step(scratch, 1.0f / 60.0f, {0.0f, 0.0f, 0.0f}, contacts, 16u) > 0u) {
            hit = true;
        }
        CHECK(world.position(ball_id).x < 2.0f);
    }
    CHECK(hit);

    scratch.shutdown();
    arena.shutdown();
}

// 11. Yawed OBB resting on large static floor must not get phantom corner torque
void test_obb_large_floor_contact_point() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));
    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(32u, arena));

    BodyDesc3D floor{};
    floor.pos = {0.0f, -0.5f, 0.0f};
    floor.half_extents = {20.0f, 0.5f, 20.0f};
    floor.shape = ShapeType::AABB;
    floor.is_static = 1u;
    floor.friction = 0.6f;
    (void)world.add_body(floor);

    BodyDesc3D box{};
    box.pos = {-2.0f, 1.0f, 3.0f};
    box.half_extents = {0.5f, 0.5f, 0.5f};
    box.shape = ShapeType::AABB;
    box.inv_mass = 1.0f;
    box.restitution = 0.0f;
    box.friction = 0.6f;
    const u32 box_id = world.add_body(box);
    CHECK(box_id != kInvalidBody);

    // Yaw 45 degrees around Y
    const f32 half_ang = 0.78539816f * 0.5f;
    world.set_orientation(box_id, {0.0f, std::sin(half_ang), 0.0f, std::cos(half_ang)});

    Contact3D contacts[16]{};
    bool saw_contact = false;
    for (u32 tick = 0u; tick < 90u; ++tick) {
        const u32 nc = world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, contacts, 16u);
        for (u32 i = 0u; i < nc; ++i) {
            saw_contact = true;
            CHECK(std::fabs(contacts[i].point.x - (-2.0f)) < 1.0f);
            CHECK(std::fabs(contacts[i].point.z - 3.0f) < 1.0f);
        }
    }
    CHECK(saw_contact);
    const Vec3 p = world.position(box_id);
    CHECK(std::fabs(p.x - (-2.0f)) < 0.25f);
    CHECK(std::fabs(p.z - 3.0f) < 0.25f);
    CHECK(p.y >= 0.40f && p.y <= 0.65f);

    scratch.shutdown();
    arena.shutdown();
}

// 12. OBB raycast, CCD trigger bypass, and sleeper wake on support removal
void test_obb_raycast_ccd_and_sleep_wake() {
    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));
    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(32u, arena));

    // A) Rotated OBB raycast: long thin bar rotated 45 deg around Y
    BodyDesc3D bar{};
    bar.pos = {0.0f, 1.0f, 5.0f};
    bar.half_extents = {2.0f, 0.5f, 0.25f};
    bar.shape = ShapeType::AABB;
    bar.is_static = 1u;
    const u32 bar_id = world.add_body(bar);
    const f32 half_ang = 0.78539816f * 0.5f;
    world.set_orientation(bar_id, {0.0f, std::sin(half_ang), 0.0f, std::cos(half_ang)});

    // Ray along -X..+X at z=6.0 hits rotated bar arm (unrotated bar would miss!)
    const RaycastHit3D obb_hit = world.raycast({-4.0f, 1.0f, 6.0f}, {1.0f, 0.0f, 0.0f}, 10.0f);
    CHECK(obb_hit.hit && obb_hit.body == bar_id);
    // Ray along +Z at x=1.9 misses rotated bar (unrotated bar would hit!)
    const RaycastHit3D obb_miss = world.raycast({1.9f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 10.0f);
    CHECK(!obb_miss.hit);

    // B) Swept-sphere CCD ignores triggers
    BodyDesc3D trig{};
    trig.pos = {20.0f, 1.0f, 0.0f};
    trig.half_extents = {0.5f, 2.0f, 2.0f};
    trig.shape = ShapeType::AABB;
    trig.is_static = 1u;
    trig.is_trigger = 1u;
    (void)world.add_body(trig);

    BodyDesc3D fast_ball{};
    fast_ball.pos = {18.0f, 1.0f, 0.0f};
    fast_ball.vel = {60.0f, 0.0f, 0.0f};
    fast_ball.radius = 0.3f;
    fast_ball.shape = ShapeType::Sphere;
    fast_ball.inv_mass = 1.0f;
    const u32 ball_id = world.add_body(fast_ball);
    CHECK(world.set_body_flags(ball_id, false, true, 1.0f));
    for (u32 tick = 0u; tick < 6u; ++tick) {
        (void)world.step(scratch, 1.0f / 60.0f, {0.0f, 0.0f, 0.0f}, nullptr, 0u);
    }
    CHECK(world.position(ball_id).x > 21.0f);
    world.remove_body(ball_id);

    // C) Sleeping dynamic box wakes and falls when static floor below it is removed
    BodyDesc3D floor{};
    floor.pos = {40.0f, -0.5f, 0.0f};
    floor.half_extents = {2.0f, 0.5f, 2.0f};
    floor.shape = ShapeType::AABB;
    floor.is_static = 1u;
    const u32 floor_id = world.add_body(floor);

    BodyDesc3D box{};
    box.pos = {40.0f, 0.5f, 0.0f};
    box.half_extents = {0.5f, 0.5f, 0.5f};
    box.shape = ShapeType::AABB;
    box.inv_mass = 1.0f;
    const u32 box_id = world.add_body(box);
    for (u32 tick = 0u; tick < 60u; ++tick) {
        (void)world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, nullptr, 0u);
    }
    CHECK(world.is_sleeping(box_id));
    const f32 y_before = world.position(box_id).y;
    world.remove_body(floor_id);
    CHECK(!world.is_sleeping(box_id));
    for (u32 tick = 0u; tick < 20u; ++tick) {
        (void)world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, nullptr, 0u);
    }
    CHECK(world.position(box_id).y < y_before - 0.2f);

    scratch.shutdown();
    arena.shutdown();
}

// 13. Rotated OBB vs Capsule (both body orders), ceiling non-step-up, NaN guards, sleep_timer hash
void test_obb_capsule_nan_ceiling_and_sleep_hash() {
    const f32 half_ang = 0.78539816f * 0.5f;  // 45 deg around Y
    const Quat yaw45{0.0f, std::sin(half_ang), 0.0f, std::cos(half_ang)};
    const Vec3 arm_pt = yaw45.rotate_vec({1.5f, 0.0f, 0.0f});  // off unrotated AABB

    for (u32 cap_first = 0u; cap_first <= 1u; ++cap_first) {
        memory::LinearArena arena;
        CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));
        memory::FrameStackAllocator scratch;
        CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

        PhysicsWorld3D world;
        CHECK(world.init(16u, arena));

        BodyDesc3D bar{};
        bar.pos = {0.0f, 1.0f, 0.0f};
        bar.half_extents = {2.0f, 0.5f, 0.3f};
        bar.shape = ShapeType::AABB;
        bar.is_static = 1u;
        bar.friction = 0.6f;

        BodyDesc3D cap{};
        cap.pos = {arm_pt.x, 2.25f, arm_pt.z};
        cap.radius = 0.3f;
        cap.height = 1.2f;
        cap.shape = ShapeType::Capsule;
        cap.inv_mass = 1.0f;
        cap.friction = 0.6f;

        u32 bar_id = kInvalidBody;
        u32 cap_id = kInvalidBody;
        if (cap_first != 0u) {
            cap_id = world.add_body(cap);
            bar_id = world.add_body(bar);
        } else {
            bar_id = world.add_body(bar);
            cap_id = world.add_body(cap);
        }
        world.set_orientation(bar_id, yaw45);

        Contact3D contacts[8]{};
        bool saw_contact = false;
        for (u32 tick = 0u; tick < 60u; ++tick) {
            const u32 nc = world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, contacts, 8u);
            if (nc > 0u) saw_contact = true;
        }
        CHECK(saw_contact);
        CHECK(world.position(cap_id).y > 1.85f);

        scratch.shutdown();
        arena.shutdown();
    }

    memory::LinearArena arena;
    CHECK(arena.init(1024ULL * 1024ULL, 64ULL * 1024ULL, memory::MEM_PHYSICS));
    memory::FrameStackAllocator scratch;
    CHECK(scratch.init(256ULL * 1024ULL, memory::MEM_PHYSICS));

    PhysicsWorld3D world;
    CHECK(world.init(16u, arena));

    // Low ceiling above grounded capsule must NOT trigger step-up
    BodyDesc3D floor{};
    floor.pos = {0.0f, -0.5f, 0.0f};
    floor.half_extents = {5.0f, 0.5f, 5.0f};
    floor.shape = ShapeType::AABB;
    floor.is_static = 1u;
    (void)world.add_body(floor);

    BodyDesc3D ceil{};
    ceil.pos = {0.0f, 1.75f, 1.0f};
    ceil.half_extents = {2.0f, 0.5f, 2.0f};  // bottom at y = 1.25
    ceil.shape = ShapeType::AABB;
    ceil.is_static = 1u;
    (void)world.add_body(ceil);

    BodyDesc3D mover{};
    mover.pos = {0.0f, 0.6f, 0.0f};
    mover.radius = 0.3f;
    mover.height = 1.2f;  // top at y = 1.20
    mover.shape = ShapeType::Capsule;
    mover.inv_mass = 1.0f;
    const u32 mover_id = world.add_body(mover);

    MoveSlideResult last_ms{};
    for (u32 tick = 0u; tick < 30u; ++tick) {
        last_ms = world.move_and_slide(mover_id, {0.0f, 0.5f, 4.0f}, 1.0f / 60.0f, 0.7f, 0.5f);
    }
    CHECK(last_ms.pos.y <= 0.75f);

    // NaN/Inf sanitization in add_body() and move_and_slide()
    const f32 nan_v = std::numeric_limits<f32>::quiet_NaN();
    const f32 inf_v = std::numeric_limits<f32>::infinity();
    BodyDesc3D bad{};
    bad.pos = {nan_v, inf_v, nan_v};
    bad.vel = {inf_v, nan_v, inf_v};
    bad.half_extents = {nan_v, -1.0f, inf_v};
    bad.restitution = nan_v;
    bad.friction = nan_v;
    bad.shape = ShapeType::AABB;
    bad.inv_mass = 1.0f;
    const u32 bad_id = world.add_body(bad);
    CHECK(bad_id != kInvalidBody);
    const Vec3 bp = world.position(bad_id);
    const Vec3 bv = world.velocity(bad_id);
    CHECK(std::isfinite(bp.x) && std::isfinite(bp.y) && std::isfinite(bp.z));
    CHECK(std::isfinite(bv.x) && std::isfinite(bv.y) && std::isfinite(bv.z));
    const MoveSlideResult bad_ms = world.move_and_slide(mover_id, {nan_v, inf_v, nan_v}, 1.0f / 60.0f);
    CHECK(std::isfinite(bad_ms.pos.x) && std::isfinite(bad_ms.pos.y) && std::isfinite(bad_ms.pos.z));
    CHECK(std::isfinite(bad_ms.vel.x) && std::isfinite(bad_ms.vel.y) && std::isfinite(bad_ms.vel.z));
    world.remove_body(bad_id);

    // sleep_timer_ contributes to state_hash() while a calm body is counting down to sleep
    BodyDesc3D calm{};
    calm.pos = {3.0f, 0.5f, 0.0f};
    calm.half_extents = {0.5f, 0.5f, 0.5f};
    calm.shape = ShapeType::AABB;
    calm.inv_mass = 1.0f;
    calm.friction = 0.6f;
    const u32 calm_id = world.add_body(calm);
    for (u32 tick = 0u; tick < 10u; ++tick) {
        (void)world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, nullptr, 0u);
    }
    CHECK(!world.is_sleeping(calm_id));
    const u64 h1 = world.state_hash();
    (void)world.step(scratch, 1.0f / 60.0f, {0.0f, -9.81f, 0.0f}, nullptr, 0u);
    CHECK(!world.is_sleeping(calm_id));
    CHECK(world.state_hash() != h1);

    scratch.shutdown();
    arena.shutdown();
}

}  // namespace

int main() {
    test_math_primitives();
    test_gravity_and_ground_landing();
    test_dynamic_sphere_aabb_bounce();
    test_raycast();
    test_move_and_slide();
    test_physics3d_determinism();
    test_particle_pool();
    test_physics3d_regressions();
    test_3d_box_stack_stability();
    test_3d_fast_sphere_ccd_no_tunnel();
    test_obb_large_floor_contact_point();
    test_obb_raycast_ccd_and_sleep_wake();
    test_obb_capsule_nan_ceiling_and_sleep_hash();
    return test::finish("test_physics3d_particles");
}
