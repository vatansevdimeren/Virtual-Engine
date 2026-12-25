#include "test_support.hpp"

#include "geai/character_joints.hpp"

#include <cmath>

namespace {

using geai::f32;
using geai::u32;
using geai::usize;
using geai::charctrl::CharacterController3D;
using geai::charctrl::GroundHit;
using geai::charctrl::MoveInput;
using geai::charctrl::WallHit;
using geai::gpu::Vec3;
using geai::joints::ConstraintSolver;
using geai::joints::DistanceJoint;
using geai::joints::Particle;
using geai::joints::SpringDamperJoint;
using geai::joints::VerletChain;

constexpr f32 kDt = 1.0f / 60.0f;

f32 dist3(Vec3 a, Vec3 b) noexcept {
    const f32 dx = a.x - b.x;
    const f32 dy = a.y - b.y;
    const f32 dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

WallHit no_wall(Vec3 /*pos*/, f32 /*radius*/, f32 /*height*/) noexcept {
    return WallHit{};
}

GroundHit flat_floor_at(f32 floor_y) noexcept {
    GroundHit h{};
    h.hit = true;
    h.ground_y = floor_y;
    h.normal = {0.0f, 1.0f, 0.0f};
    return h;
}

void test_grounding_and_movement() {
    CharacterController3D cc{};
    cc.state.pos = {0.0f, 2.0f, 0.0f};

    const auto ground_fn = [](Vec3 /*pos*/, f32 /*r*/, f32 /*probe*/) noexcept -> GroundHit {
        return flat_floor_at(0.0f);
    };

    // Fall to floor
    MoveInput idle{};
    for (u32 i = 0u; i < 60u; ++i) {
        cc.step(idle, kDt, ground_fn, no_wall);
    }

    CHECK(cc.state.grounded);
    CHECK(std::fabs(cc.state.pos.y) < 1e-4f);
    CHECK(std::fabs(cc.state.vel.y) < 1e-4f);
    CHECK(std::fabs(cc.state.ground_normal.y - 1.0f) < 1e-4f);

    // Sprint forward along +X
    MoveInput sprint{};
    sprint.wish_dir = {1.0f, 0.0f, 0.0f};
    sprint.sprint = true;
    for (u32 i = 0u; i < 30u; ++i) {
        cc.step(sprint, kDt, ground_fn, no_wall);
    }
    CHECK(cc.state.grounded);
    CHECK(cc.state.sprinting);
    CHECK(!cc.state.crouching);
    CHECK(cc.state.vel.x > cc.config.move_speed * 1.3f);
    CHECK(cc.state.pos.x > 2.0f);

    // Crouch slows speed and disables sprint
    MoveInput crouch{};
    crouch.wish_dir = {1.0f, 0.0f, 0.0f};
    crouch.sprint = true;
    crouch.crouch = true;
    for (u32 i = 0u; i < 30u; ++i) {
        cc.step(crouch, kDt, ground_fn, no_wall);
    }
    CHECK(cc.state.crouching);
    CHECK(!cc.state.sprinting);
    CHECK(cc.state.vel.x < cc.config.move_speed * 0.7f);
}

void test_coyote_time_jump() {
    // Platform exists for x <= 2.0, void beyond x > 2.0
    const auto ledge_ground = [](Vec3 pos, f32 /*r*/, f32 /*probe*/) noexcept -> GroundHit {
        if (pos.x <= 2.0f) {
            return flat_floor_at(0.0f);
        }
        return GroundHit{};
    };

    // Case 1: Jump within coyote_time after walking off ledge -> succeeds
    CharacterController3D cc{};
    cc.state.pos = {1.9f, 0.0f, 0.0f};
    cc.state.grounded = true;
    cc.state.coyote_timer = cc.config.coyote_time;

    MoveInput walk_right{};
    walk_right.wish_dir = {1.0f, 0.0f, 0.0f};

    // Walk off the ledge
    for (u32 i = 0u; i < 10u && cc.state.grounded; ++i) {
        cc.step(walk_right, kDt, ledge_ground, no_wall);
    }
    CHECK(!cc.state.grounded);
    CHECK(cc.state.coyote_timer > 0.0f);

    // Wait 3 frames (~0.05s < 0.12s coyote_time) then press jump
    for (u32 i = 0u; i < 3u; ++i) {
        cc.step(walk_right, kDt, ledge_ground, no_wall);
    }
    CHECK(!cc.state.grounded);
    CHECK(cc.state.coyote_timer > 0.0f);

    MoveInput jump_in = walk_right;
    jump_in.jump_pressed = true;
    cc.step(jump_in, kDt, ledge_ground, no_wall);
    CHECK(cc.state.vel.y > cc.config.jump_speed * 0.8f);
    CHECK(cc.state.coyote_timer == 0.0f);

    // Case 2: Wait past coyote_time after walking off ledge -> jump rejected
    CharacterController3D cc2{};
    cc2.state.pos = {1.9f, 0.0f, 0.0f};
    cc2.state.grounded = true;
    cc2.state.coyote_timer = cc2.config.coyote_time;

    for (u32 i = 0u; i < 10u && cc2.state.grounded; ++i) {
        cc2.step(walk_right, kDt, ledge_ground, no_wall);
    }
    CHECK(!cc2.state.grounded);

    // Wait 12 frames (~0.20s > 0.12s coyote_time)
    for (u32 i = 0u; i < 12u; ++i) {
        cc2.step(walk_right, kDt, ledge_ground, no_wall);
    }
    CHECK(cc2.state.coyote_timer == 0.0f);
    cc2.step(jump_in, kDt, ledge_ground, no_wall);
    CHECK(cc2.state.vel.y < 0.0f);
}

void test_jump_buffering_before_landing() {
    const auto ground_fn = [](Vec3 /*pos*/, f32 /*r*/, f32 /*probe*/) noexcept -> GroundHit {
        return flat_floor_at(0.0f);
    };

    CharacterController3D cc{};
    cc.state.pos = {0.0f, 0.35f, 0.0f};
    cc.state.vel = {0.0f, -6.0f, 0.0f};
    cc.state.grounded = false;
    cc.state.coyote_timer = 0.0f;

    // Press jump while airborne (~0.05s before landing)
    MoveInput jump_press{};
    jump_press.jump_pressed = true;
    cc.step(jump_press, kDt, ground_fn, no_wall);
    CHECK(!cc.state.grounded);
    CHECK(cc.state.jump_buffer_timer > 0.0f);

    // Step with no jump input until touchdown -> buffered jump must fire automatically
    MoveInput idle{};
    bool jumped = false;
    for (u32 i = 0u; i < 10u; ++i) {
        cc.step(idle, kDt, ground_fn, no_wall);
        if (cc.state.vel.y >= cc.config.jump_speed * 0.9f) {
            jumped = true;
            break;
        }
    }
    CHECK(jumped);
    CHECK(!cc.state.grounded);
    CHECK(cc.state.jump_buffer_timer == 0.0f);
}

void test_steep_slope_rejection() {
    // 60-degree slope (normal.y = cos(60 deg) = 0.5 < cos(45 deg) = 0.7071)
    constexpr f32 kSlopeAngle = 60.0f * (3.14159265358979323846f / 180.0f);
    const f32 nx = std::sin(kSlopeAngle);
    const f32 ny = std::cos(kSlopeAngle);

    const auto steep_ground = [nx, ny](Vec3 pos, f32 /*r*/, f32 /*probe*/) noexcept -> GroundHit {
        GroundHit h{};
        h.hit = true;
        // Plane: nx * x + ny * y = 0  =>  y = -(nx / ny) * x
        h.ground_y = -(nx / ny) * pos.x;
        h.normal = {nx, ny, 0.0f};
        return h;
    };

    CharacterController3D cc{};
    cc.config.max_slope_deg = 45.0f;
    cc.state.pos = {0.0f, 0.05f, 0.0f};
    cc.state.vel = {0.0f, -2.0f, 0.0f};

    MoveInput idle{};
    for (u32 i = 0u; i < 30u; ++i) {
        cc.step(idle, kDt, steep_ground, no_wall);
    }

    // Must NOT be grounded on a 60-degree slope, and should slide down (+X, -Y)
    CHECK(!cc.state.grounded);
    CHECK(cc.state.pos.x > 0.1f);
    CHECK(cc.state.pos.y < -0.1f);

    // By contrast, a 30-degree slope (normal.y = 0.866 >= 0.7071) IS walkable
    constexpr f32 kGentleAngle = 30.0f * (3.14159265358979323846f / 180.0f);
    const f32 gnx = std::sin(kGentleAngle);
    const f32 gny = std::cos(kGentleAngle);
    const auto gentle_ground = [gnx, gny](Vec3 pos, f32 /*r*/, f32 /*probe*/) noexcept -> GroundHit {
        GroundHit h{};
        h.hit = true;
        h.ground_y = -(gnx / gny) * pos.x;
        h.normal = {gnx, gny, 0.0f};
        return h;
    };

    CharacterController3D cc_gentle{};
    cc_gentle.config.max_slope_deg = 45.0f;
    cc_gentle.state.pos = {0.0f, 0.05f, 0.0f};
    for (u32 i = 0u; i < 15u; ++i) {
        cc_gentle.step(idle, kDt, gentle_ground, no_wall);
    }
    CHECK(cc_gentle.state.grounded);
}

void test_wall_slide_and_step_up() {
    const auto flat_ground = [](Vec3 /*pos*/, f32 /*r*/, f32 /*probe*/) noexcept -> GroundHit {
        return flat_floor_at(0.0f);
    };

    // Vertical wall at x = 1.0 facing -X (normal = {-1, 0, 0})
    const auto wall_at_x1 = [](Vec3 pos, f32 radius, f32 /*height*/) noexcept -> WallHit {
        WallHit h{};
        const f32 pen = (pos.x + radius) - 1.0f;
        if (pen > 0.0f) {
            h.hit = true;
            h.normal = {-1.0f, 0.0f, 0.0f};
            h.penetration = pen;
        }
        return h;
    };

    CharacterController3D cc{};
    cc.state.pos = {0.5f, 0.0f, 0.0f};
    cc.state.grounded = true;

    // Move diagonally into the wall (+X, +Z)
    MoveInput diag{};
    diag.wish_dir = {0.70710678f, 0.0f, 0.70710678f};

    for (u32 i = 0u; i < 45u; ++i) {
        cc.step(diag, kDt, flat_ground, wall_at_x1);
    }

    // Should be stopped at x <= 1.0 - radius, while sliding cleanly along +Z
    CHECK(cc.state.pos.x <= 1.0f - cc.config.radius + 1e-3f);
    CHECK(cc.state.pos.z > 1.5f);
    CHECK(cc.state.vel.x <= 1e-3f);
    CHECK(cc.state.vel.z > 2.0f);

    // Step-up test: ledge of height 0.30 (<= step_height 0.40) at x >= 1.0
    constexpr f32 kStepY = 0.30f;
    const auto step_ground = [](Vec3 pos, f32 radius, f32 /*probe*/) noexcept -> GroundHit {
        return flat_floor_at((pos.x + radius) >= 1.0f ? kStepY : 0.0f);
    };
    const auto step_wall = [](Vec3 pos, f32 radius, f32 /*height*/) noexcept -> WallHit {
        WallHit h{};
        if (pos.y < kStepY - 1e-3f) {
            const f32 pen = (pos.x + radius) - 1.0f;
            if (pen > 0.0f) {
                h.hit = true;
                h.normal = {-1.0f, 0.0f, 0.0f};
                h.penetration = pen;
            }
        }
        return h;
    };

    CharacterController3D cc_step{};
    cc_step.state.pos = {0.4f, 0.0f, 0.0f};
    cc_step.state.grounded = true;

    MoveInput walk_x{};
    walk_x.wish_dir = {1.0f, 0.0f, 0.0f};
    for (u32 i = 0u; i < 30u; ++i) {
        cc_step.step(walk_x, kDt, step_ground, step_wall);
    }
    CHECK(cc_step.state.grounded);
    CHECK(cc_step.state.pos.x > 1.0f);
    CHECK(std::fabs(cc_step.state.pos.y - kStepY) < 1e-3f);
}

void test_distance_and_spring_joints() {
    // 1. DistanceJoint convergence with one pinned particle and one free particle
    Particle particles[2]{};
    particles[0].pos = {0.0f, 0.0f, 0.0f};
    particles[0].inv_mass = 0.0f;  // pinned
    particles[1].pos = {5.0f, 0.0f, 0.0f};
    particles[1].inv_mass = 1.0f;

    DistanceJoint dj{};
    dj.body_a = 0u;
    dj.body_b = 1u;
    dj.rest_length = 2.0f;
    dj.stiffness = 0.5f;

    ConstraintSolver::solve_distance_joints(particles, 2u, &dj, 1u, 16u);
    CHECK(std::fabs(particles[0].pos.x) < 1e-6f);  // pinned did not move
    CHECK(std::fabs(dist3(particles[0].pos, particles[1].pos) - 2.0f) < 1e-3f);

    // 2. Two free particles with unequal inverse masses
    Particle pair[2]{};
    pair[0].pos = {0.0f, 0.0f, 0.0f};
    pair[0].inv_mass = 1.0f;
    pair[1].pos = {4.0f, 0.0f, 0.0f};
    pair[1].inv_mass = 3.0f;

    DistanceJoint stiff_dj{};
    stiff_dj.body_a = 0u;
    stiff_dj.body_b = 1u;
    stiff_dj.rest_length = 2.0f;
    stiff_dj.stiffness = 1.0f;
    stiff_dj.solve(pair[0], pair[1]);

    // Total error = 2.0; weighted by inv_mass (1:3) => A moves +0.5, B moves -1.5
    CHECK(std::fabs(pair[0].pos.x - 0.5f) < 1e-5f);
    CHECK(std::fabs(pair[1].pos.x - 2.5f) < 1e-5f);
    CHECK(std::fabs(dist3(pair[0].pos, pair[1].pos) - 2.0f) < 1e-5f);

    // 3. SpringDamperJoint Hooke's law + damping convergence
    Particle sp[2]{};
    sp[0].pos = {0.0f, 0.0f, 0.0f};
    sp[0].inv_mass = 0.0f;
    sp[1].pos = {3.0f, 0.0f, 0.0f};
    sp[1].inv_mass = 1.0f;

    SpringDamperJoint sj{};
    sj.body_a = 0u;
    sj.body_b = 1u;
    sj.rest_length = 1.0f;
    sj.stiffness = 40.0f;
    sj.damping = 8.0f;

    ConstraintSolver solver{};
    solver.gravity = {0.0f, 0.0f, 0.0f};
    for (u32 i = 0u; i < 300u; ++i) {
        solver.step(sp, 2u, nullptr, 0u, &sj, 1u, kDt);
    }
    CHECK(std::fabs(sp[1].pos.x - 1.0f) < 1e-2f);
    CHECK(std::fabs(sp[1].vel.x) < 1e-2f);
}

void test_verlet_chain_gravity_pins_and_determinism() {
    VerletChain chain{};
    const Vec3 anchor{0.0f, 10.0f, 0.0f};
    CHECK(chain.init(10u, anchor, {1.0f, 0.0f, 0.0f}, 0.5f, true, false));
    chain.gravity = {0.0f, -9.81f, 0.0f};
    chain.wind = {1.5f, 0.0f, 0.0f};
    chain.damping = 0.99f;
    chain.constraint_iterations = 12u;

    for (u32 i = 0u; i < 240u; ++i) {
        chain.step(kDt);
    }

    CHECK(chain.all_finite());
    // Pinned start node must remain rock-solid at anchor
    CHECK(dist3(chain.nodes[0].pos, anchor) < 1e-6f);
    // Free end node must hang below anchor due to gravity and deflect +X due to wind
    const Vec3 tip = chain.nodes[chain.node_count - 1u].pos;
    CHECK(tip.y < anchor.y - 3.0f);
    CHECK(tip.x > anchor.x + 0.1f);
    // Segment length constraint must stay tight
    CHECK(chain.max_segment_error() < 0.02f);

    // Determinism check: identical second run produces bit-identical positions
    VerletChain chain2{};
    CHECK(chain2.init(10u, anchor, {1.0f, 0.0f, 0.0f}, 0.5f, true, false));
    chain2.gravity = {0.0f, -9.81f, 0.0f};
    chain2.wind = {1.5f, 0.0f, 0.0f};
    chain2.damping = 0.99f;
    chain2.constraint_iterations = 12u;

    for (u32 i = 0u; i < 240u; ++i) {
        chain2.step(kDt);
    }

    for (usize i = 0u; i < chain.node_count; ++i) {
        CHECK(chain.nodes[i].pos.x == chain2.nodes[i].pos.x);
        CHECK(chain.nodes[i].pos.y == chain2.nodes[i].pos.y);
        CHECK(chain.nodes[i].pos.z == chain2.nodes[i].pos.z);
    }
}

}  // namespace

int main() {
    test_grounding_and_movement();
    test_coyote_time_jump();
    test_jump_buffering_before_landing();
    test_steep_slope_rejection();
    test_wall_slide_and_step_up();
    test_distance_and_spring_joints();
    test_verlet_chain_gravity_pins_and_determinism();
    return ::test::finish("test_character_joints");
}
