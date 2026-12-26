#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>

namespace geai {

namespace detail {

inline constexpr f32 kPi = 3.14159265358979323846f;
inline constexpr f32 kDegToRad = kPi / 180.0f;
inline constexpr f32 kEpsilon = 1e-6f;

constexpr gpu::Vec3 vec3_add(gpu::Vec3 a, gpu::Vec3 b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

constexpr gpu::Vec3 vec3_sub(gpu::Vec3 a, gpu::Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

constexpr gpu::Vec3 vec3_scale(gpu::Vec3 v, f32 s) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

constexpr f32 vec3_dot(gpu::Vec3 a, gpu::Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

constexpr f32 vec3_length_sq(gpu::Vec3 v) noexcept {
    return v.x * v.x + v.y * v.y + v.z * v.z;
}

inline f32 vec3_length(gpu::Vec3 v) noexcept {
    return std::sqrt(vec3_length_sq(v));
}

inline gpu::Vec3 vec3_normalize(gpu::Vec3 v, gpu::Vec3 fallback = {0.0f, 0.0f, 0.0f}) noexcept {
    const f32 len_sq = vec3_length_sq(v);
    if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
        return fallback;
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

inline bool vec3_is_finite(gpu::Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline gpu::Vec3 vec3_sanitize(gpu::Vec3 v, gpu::Vec3 fallback = {0.0f, 0.0f, 0.0f}) noexcept {
    return vec3_is_finite(v) ? v : fallback;
}

constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace detail

// ============================================================================
// 3D Deterministic Character Controller
// ============================================================================

namespace charctrl {

struct CharacterConfig {
    f32 radius = 0.35f;
    f32 height = 1.8f;
    f32 crouch_height = 1.1f;
    f32 max_slope_deg = 45.0f;
    f32 step_height = 0.4f;
    f32 gravity = -24.0f;
    f32 move_speed = 6.0f;
    f32 sprint_mult = 1.5f;
    f32 crouch_mult = 0.55f;
    f32 jump_speed = 9.0f;
    f32 coyote_time = 0.12f;
    f32 jump_buffer_time = 0.12f;
    f32 air_control = 0.35f;
    f32 ground_accel = 45.0f;
    f32 max_fall_speed = 50.0f;
    f32 ground_snap_dist = 0.08f;
};

struct CharacterState {
    gpu::Vec3 pos{0.0f, 0.0f, 0.0f};
    gpu::Vec3 vel{0.0f, 0.0f, 0.0f};
    bool grounded = false;
    bool crouching = false;
    bool sprinting = false;
    f32 coyote_timer = 0.0f;
    f32 jump_buffer_timer = 0.0f;
    gpu::Vec3 ground_normal{0.0f, 1.0f, 0.0f};
};

struct MoveInput {
    gpu::Vec3 wish_dir{0.0f, 0.0f, 0.0f};
    bool jump_pressed = false;
    bool sprint = false;
    bool crouch = false;
};

struct GroundHit {
    bool hit = false;
    f32 ground_y = 0.0f;
    gpu::Vec3 normal{0.0f, 1.0f, 0.0f};
};

struct WallHit {
    bool hit = false;
    gpu::Vec3 normal{0.0f, 0.0f, 0.0f};
    f32 penetration = 0.0f;
};

class CharacterController3D {
public:
    using Config = CharacterConfig;
    using State = CharacterState;

    Config config{};
    State state{};

    constexpr CharacterController3D() noexcept = default;
    constexpr explicit CharacterController3D(const Config& cfg) noexcept : config(cfg) {}

    f32 active_height() const noexcept {
        return state.crouching ? config.crouch_height : config.height;
    }

    f32 min_walkable_normal_y() const noexcept {
        const f32 clamped_deg = detail::clamp_f32(config.max_slope_deg, 0.0f, 89.0f);
        return std::cos(clamped_deg * detail::kDegToRad);
    }

    template <typename GroundQueryFn, typename WallQueryFn>
    void step(const MoveInput& in, f32 dt, GroundQueryFn&& ground_fn, WallQueryFn&& wall_fn) noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f) {
            return;
        }

        state.pos = detail::vec3_sanitize(state.pos);
        state.vel = detail::vec3_sanitize(state.vel);
        state.ground_normal = detail::vec3_normalize(state.ground_normal, {0.0f, 1.0f, 0.0f});

        // 1. Sanitize horizontal wish direction
        gpu::Vec3 wish{
            std::isfinite(in.wish_dir.x) ? in.wish_dir.x : 0.0f,
            0.0f,
            std::isfinite(in.wish_dir.z) ? in.wish_dir.z : 0.0f,
        };
        const f32 wish_len_sq = wish.x * wish.x + wish.z * wish.z;
        const f32 wish_len = (wish_len_sq > 1e-12f) ? std::sqrt(wish_len_sq) : 0.0f;
        if (wish_len > 1.0f) {
            const f32 inv = 1.0f / wish_len;
            wish.x *= inv;
            wish.z *= inv;
        }

        // 2. Update stance flags
        state.crouching = in.crouch;
        state.sprinting = in.sprint && !state.crouching && (wish_len > 1e-4f);
        const f32 capsule_h = active_height();
        const f32 min_slope_ny = min_walkable_normal_y();

        // 3. Update coyote & jump buffer timers
        if (state.grounded) {
            state.coyote_timer = config.coyote_time;
        } else {
            state.coyote_timer = std::max(0.0f, state.coyote_timer - dt);
        }

        if (in.jump_pressed) {
            state.jump_buffer_timer = config.jump_buffer_time;
        } else {
            state.jump_buffer_timer = std::max(0.0f, state.jump_buffer_timer - dt);
        }
        bool wants_jump = in.jump_pressed || (state.jump_buffer_timer > 0.0f);

        // 4. Horizontal acceleration / air control
        f32 speed_mult = 1.0f;
        if (state.sprinting) {
            speed_mult = config.sprint_mult;
        } else if (state.crouching) {
            speed_mult = config.crouch_mult;
        }
        const f32 target_vx = wish.x * (config.move_speed * speed_mult);
        const f32 target_vz = wish.z * (config.move_speed * speed_mult);

        if (state.grounded) {
            const f32 max_dv = config.ground_accel * dt;
            const f32 dvx = target_vx - state.vel.x;
            const f32 dvz = target_vz - state.vel.z;
            const f32 dv_len = std::sqrt(dvx * dvx + dvz * dvz);
            if (dv_len <= max_dv || dv_len <= 1e-12f) {
                state.vel.x = target_vx;
                state.vel.z = target_vz;
            } else {
                const f32 scale = max_dv / dv_len;
                state.vel.x += dvx * scale;
                state.vel.z += dvz * scale;
            }
        } else if (wish_len > 1e-4f) {
            const f32 max_dv = config.ground_accel * detail::clamp_f32(config.air_control, 0.0f, 1.0f) * dt;
            const f32 dvx = target_vx - state.vel.x;
            const f32 dvz = target_vz - state.vel.z;
            const f32 dv_len = std::sqrt(dvx * dvx + dvz * dvz);
            if (dv_len <= max_dv || dv_len <= 1e-12f) {
                state.vel.x = target_vx;
                state.vel.z = target_vz;
            } else {
                const f32 scale = max_dv / dv_len;
                state.vel.x += dvx * scale;
                state.vel.z += dvz * scale;
            }
        }

        // 5. Execute jump if buffered (or pressed this frame) and grounded or within coyote window
        const auto trigger_jump = [&]() noexcept {
            state.vel.y = config.jump_speed;
            state.grounded = false;
            state.coyote_timer = 0.0f;
            state.jump_buffer_timer = 0.0f;
            wants_jump = false;
            state.ground_normal = {0.0f, 1.0f, 0.0f};
        };

        if (wants_jump && (state.grounded || state.coyote_timer > 0.0f)) {
            trigger_jump();
        }

        // 6. Gravity
        if (!state.grounded) {
            state.vel.y += config.gravity * dt;
            if (state.vel.y < -config.max_fall_speed) {
                state.vel.y = -config.max_fall_speed;
            }
        }

        // 7. Horizontal integration + step-up & wall-sliding resolution
        const gpu::Vec3 prev_pos = state.pos;
        const bool was_grounded = state.grounded;
        bool stepped_up = false;

        state.pos.x += state.vel.x * dt;
        state.pos.z += state.vel.z * dt;

        constexpr u32 kMaxWallIters = 4u;
        for (u32 iter = 0u; iter < kMaxWallIters; ++iter) {
            const WallHit wh = wall_fn(state.pos, config.radius, capsule_h);
            if (!wh.hit || !std::isfinite(wh.penetration) || wh.penetration <= detail::kEpsilon) {
                break;
            }

            const gpu::Vec3 wn = detail::vec3_normalize(wh.normal);
            if (detail::vec3_length_sq(wn) <= 1e-12f) {
                break;
            }

            // Attempt step-up if grounded and colliding with a mostly vertical obstacle
            if (was_grounded && !stepped_up && config.step_height > 0.0f && std::fabs(wn.y) < 0.35f) {
                const gpu::Vec3 lifted{state.pos.x, prev_pos.y + config.step_height, state.pos.z};
                const WallHit lifted_wh = wall_fn(lifted, config.radius, capsule_h);
                const bool lifted_clear = !lifted_wh.hit || lifted_wh.penetration <= 1e-4f;
                if (lifted_clear) {
                    const f32 step_probe = config.step_height + config.ground_snap_dist;
                    GroundHit step_gh = ground_fn(lifted, config.radius, step_probe);
                    f32 dy = (step_gh.hit && std::isfinite(step_gh.ground_y))
                        ? (step_gh.ground_y - prev_pos.y)
                        : -1.0f;
                    // If center probe is still over the lower floor, probe ahead at capsule leading edge
                    if (dy <= 1e-4f) {
                        const f32 ahead = config.radius + 0.02f;
                        const gpu::Vec3 lifted_ahead{
                            state.pos.x - wn.x * ahead,
                            prev_pos.y + config.step_height,
                            state.pos.z - wn.z * ahead,
                        };
                        step_gh = ground_fn(lifted_ahead, config.radius, step_probe);
                        dy = (step_gh.hit && std::isfinite(step_gh.ground_y))
                            ? (step_gh.ground_y - prev_pos.y)
                            : -1.0f;
                    }
                    if (step_gh.hit && std::isfinite(step_gh.ground_y)) {
                        const gpu::Vec3 sn = detail::vec3_normalize(step_gh.normal, {0.0f, 1.0f, 0.0f});
                        if (sn.y >= min_slope_ny && dy > 1e-4f && dy <= config.step_height + 1e-4f) {
                            state.pos.y = step_gh.ground_y;
                            if (state.vel.y < 0.0f) {
                                state.vel.y = 0.0f;
                            }
                            state.grounded = true;
                            state.ground_normal = sn;
                            state.coyote_timer = config.coyote_time;
                            stepped_up = true;
                            continue;
                        }
                    }
                }
            }

            // Wall-slide: depenetrate and project velocity onto the wall tangent plane
            state.pos = detail::vec3_add(state.pos, detail::vec3_scale(wn, wh.penetration));
            const f32 vn = detail::vec3_dot(state.vel, wn);
            if (vn < 0.0f) {
                state.vel = detail::vec3_sub(state.vel, detail::vec3_scale(wn, vn));
            }
        }

        // 8. Vertical integration & ground / slope resolution
        if (!stepped_up) {
            state.pos.y += state.vel.y * dt;

            if (state.vel.y <= 0.0f) {
                const f32 probe_dist = was_grounded
                    ? (config.step_height + config.ground_snap_dist)
                    : config.ground_snap_dist;
                const GroundHit gh = ground_fn(state.pos, config.radius, probe_dist);

                if (gh.hit && std::isfinite(gh.ground_y)) {
                    const gpu::Vec3 gn = detail::vec3_normalize(gh.normal, {0.0f, 1.0f, 0.0f});
                    const f32 dist_above = state.pos.y - gh.ground_y;
                    const bool walkable = (gn.y >= min_slope_ny);

                    if (walkable) {
                        const f32 snap_limit = was_grounded ? config.ground_snap_dist : 0.02f;
                        if (dist_above <= snap_limit && dist_above >= -(config.step_height + 0.5f)) {
                            state.pos.y = gh.ground_y;
                            if (state.vel.y < 0.0f) {
                                state.vel.y = 0.0f;
                            }
                            state.grounded = true;
                            state.ground_normal = gn;
                            state.coyote_timer = config.coyote_time;

                            // Immediate buffered jump on landing
                            if (wants_jump) {
                                trigger_jump();
                            }
                        } else {
                            state.grounded = false;
                        }
                    } else {
                        // Steep-slope rejection: cannot stand/ground; slide down slope plane
                        state.grounded = false;
                        state.ground_normal = {0.0f, 1.0f, 0.0f};
                        if (dist_above <= 0.02f) {
                            if (state.pos.y < gh.ground_y) {
                                state.pos.y = gh.ground_y;
                            }
                            const f32 vn = detail::vec3_dot(state.vel, gn);
                            if (vn < 0.0f) {
                                state.vel = detail::vec3_sub(state.vel, detail::vec3_scale(gn, vn));
                            }
                        }
                    }
                } else {
                    state.grounded = false;
                    state.ground_normal = {0.0f, 1.0f, 0.0f};
                }
            } else {
                state.grounded = false;
                state.ground_normal = {0.0f, 1.0f, 0.0f};
            }
        }

        state.pos = detail::vec3_sanitize(state.pos);
        state.vel = detail::vec3_sanitize(state.vel);
    }
};

}  // namespace charctrl

// ============================================================================
// Physics Constraints & Verlet Cloth/Rope Solver
// ============================================================================

namespace joints {

struct Particle {
    gpu::Vec3 pos{0.0f, 0.0f, 0.0f};
    gpu::Vec3 vel{0.0f, 0.0f, 0.0f};
    f32 inv_mass = 1.0f;  // 0.0f = pinned / infinite mass
};

struct DistanceJoint {
    u32 body_a = 0u;
    u32 body_b = 1u;
    f32 rest_length = 1.0f;
    f32 stiffness = 1.0f;

    void solve(gpu::Vec3& pos_a, f32 inv_mass_a, gpu::Vec3& pos_b, f32 inv_mass_b) const noexcept {
        const f32 w_a = (inv_mass_a > 0.0f && std::isfinite(inv_mass_a)) ? inv_mass_a : 0.0f;
        const f32 w_b = (inv_mass_b > 0.0f && std::isfinite(inv_mass_b)) ? inv_mass_b : 0.0f;
        const f32 w_sum = w_a + w_b;
        if (w_sum <= 1e-12f) {
            return;
        }

        const gpu::Vec3 delta = detail::vec3_sub(pos_b, pos_a);
        const f32 dist = detail::vec3_length(delta);
        if (!std::isfinite(dist) || dist <= 1e-12f) {
            return;
        }

        const f32 k = detail::clamp_f32(stiffness, 0.0f, 1.0f);
        const f32 err = dist - rest_length;
        const f32 factor = (err / dist) * (k / w_sum);
        const gpu::Vec3 corr = detail::vec3_scale(delta, factor);

        pos_a = detail::vec3_add(pos_a, detail::vec3_scale(corr, w_a));
        pos_b = detail::vec3_sub(pos_b, detail::vec3_scale(corr, w_b));
    }

    void solve(Particle& a, Particle& b) const noexcept {
        solve(a.pos, a.inv_mass, b.pos, b.inv_mass);
    }
};

struct SpringDamperJoint {
    u32 body_a = 0u;
    u32 body_b = 1u;
    f32 rest_length = 1.0f;
    f32 stiffness = 50.0f;
    f32 damping = 4.0f;

    gpu::Vec3 compute_force_on_a(
        gpu::Vec3 pos_a,
        gpu::Vec3 vel_a,
        gpu::Vec3 pos_b,
        gpu::Vec3 vel_b) const noexcept {
        const gpu::Vec3 delta = detail::vec3_sub(pos_b, pos_a);
        const f32 dist = detail::vec3_length(delta);
        if (!std::isfinite(dist) || dist <= 1e-12f) {
            return {0.0f, 0.0f, 0.0f};
        }

        const gpu::Vec3 dir = detail::vec3_scale(delta, 1.0f / dist);
        const f32 stretch = dist - rest_length;
        const gpu::Vec3 rel_vel = detail::vec3_sub(vel_b, vel_a);
        const f32 rel_speed_along = detail::vec3_dot(rel_vel, dir);
        const f32 force_mag = stiffness * stretch + damping * rel_speed_along;
        if (!std::isfinite(force_mag)) {
            return {0.0f, 0.0f, 0.0f};
        }
        return detail::vec3_scale(dir, force_mag);
    }

    void apply(Particle& a, Particle& b, f32 dt) const noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f) {
            return;
        }
        const gpu::Vec3 force_a = compute_force_on_a(a.pos, a.vel, b.pos, b.vel);
        if (a.inv_mass > 0.0f) {
            a.vel = detail::vec3_add(a.vel, detail::vec3_scale(force_a, a.inv_mass * dt));
        }
        if (b.inv_mass > 0.0f) {
            b.vel = detail::vec3_sub(b.vel, detail::vec3_scale(force_a, b.inv_mass * dt));
        }
    }
};

class ConstraintSolver {
public:
    u32 position_iterations = 8u;
    gpu::Vec3 gravity{0.0f, -9.81f, 0.0f};
    f32 linear_damping = 0.0f;

    static void solve_distance_joints(
        Particle* particles,
        usize particle_count,
        const DistanceJoint* joints,
        usize joint_count,
        u32 iterations = 8u) noexcept {
        if (particles == nullptr || joints == nullptr || particle_count == 0u || joint_count == 0u) {
            return;
        }
        for (u32 iter = 0u; iter < iterations; ++iter) {
            for (usize i = 0u; i < joint_count; ++i) {
                const DistanceJoint& j = joints[i];
                if (j.body_a < particle_count && j.body_b < particle_count && j.body_a != j.body_b) {
                    j.solve(particles[j.body_a], particles[j.body_b]);
                }
            }
        }
    }

    static void apply_spring_dampers(
        Particle* particles,
        usize particle_count,
        const SpringDamperJoint* springs,
        usize spring_count,
        f32 dt) noexcept {
        if (particles == nullptr || springs == nullptr || particle_count == 0u || spring_count == 0u) {
            return;
        }
        if (!std::isfinite(dt) || dt <= 0.0f) {
            return;
        }
        for (usize i = 0u; i < spring_count; ++i) {
            const SpringDamperJoint& s = springs[i];
            if (s.body_a < particle_count && s.body_b < particle_count && s.body_a != s.body_b) {
                s.apply(particles[s.body_a], particles[s.body_b], dt);
            }
        }
    }

    void step(
        Particle* particles,
        usize particle_count,
        const DistanceJoint* distance_joints,
        usize distance_count,
        const SpringDamperJoint* springs,
        usize spring_count,
        f32 dt) const noexcept {
        if (particles == nullptr || particle_count == 0u || !std::isfinite(dt) || dt <= 0.0f) {
            return;
        }

        const f32 damp_factor = std::max(0.0f, 1.0f - detail::clamp_f32(linear_damping, 0.0f, 1.0f) * dt);

        // 1. Apply gravity
        for (usize i = 0u; i < particle_count; ++i) {
            if (particles[i].inv_mass > 0.0f) {
                particles[i].vel = detail::vec3_add(particles[i].vel, detail::vec3_scale(gravity, dt));
            }
        }

        // 2. Apply spring-damper forces
        apply_spring_dampers(particles, particle_count, springs, spring_count, dt);

        // 3. Symplectic Euler integration
        for (usize i = 0u; i < particle_count; ++i) {
            if (particles[i].inv_mass > 0.0f) {
                particles[i].vel = detail::vec3_scale(particles[i].vel, damp_factor);
                particles[i].pos = detail::vec3_add(particles[i].pos, detail::vec3_scale(particles[i].vel, dt));
            }
        }

        // 4. Iterative positional distance constraint solve
        solve_distance_joints(particles, particle_count, distance_joints, distance_count, position_iterations);

        // 5. Finite safety guard
        for (usize i = 0u; i < particle_count; ++i) {
            particles[i].pos = detail::vec3_sanitize(particles[i].pos);
            particles[i].vel = detail::vec3_sanitize(particles[i].vel);
        }
    }
};

struct VerletNode {
    gpu::Vec3 pos{0.0f, 0.0f, 0.0f};
    gpu::Vec3 prev_pos{0.0f, 0.0f, 0.0f};
    bool pinned = false;
};

template <usize MaxNodes = 128u>
class VerletChainT {
public:
    static constexpr usize kMaxNodes = MaxNodes;

    std::array<VerletNode, MaxNodes> nodes{};
    usize node_count = 0u;
    f32 segment_length = 0.25f;
    f32 stiffness = 1.0f;
    f32 damping = 0.99f;
    u32 constraint_iterations = 8u;
    gpu::Vec3 gravity{0.0f, -9.81f, 0.0f};
    gpu::Vec3 wind{0.0f, 0.0f, 0.0f};

    bool init(
        usize count,
        gpu::Vec3 start_pos,
        gpu::Vec3 direction,
        f32 seg_len,
        bool pin_start = true,
        bool pin_end = false) noexcept {
        if (count < 2u || count > MaxNodes || !std::isfinite(seg_len) || seg_len <= 0.0f) {
            node_count = 0u;
            return false;
        }

        const gpu::Vec3 dir = detail::vec3_normalize(direction, {0.0f, -1.0f, 0.0f});
        const gpu::Vec3 origin = detail::vec3_sanitize(start_pos);

        node_count = count;
        segment_length = seg_len;

        for (usize i = 0u; i < count; ++i) {
            const gpu::Vec3 p = detail::vec3_add(origin, detail::vec3_scale(dir, seg_len * static_cast<f32>(i)));
            nodes[i].pos = p;
            nodes[i].prev_pos = p;
            nodes[i].pinned = false;
        }
        nodes[0].pinned = pin_start;
        nodes[count - 1u].pinned = pin_end;
        return true;
    }

    void set_pinned(usize index, bool pinned) noexcept {
        if (index < node_count) {
            nodes[index].pinned = pinned;
            if (pinned) {
                nodes[index].prev_pos = nodes[index].pos;
            }
        }
    }

    void set_node_position(usize index, gpu::Vec3 pos, bool reset_velocity = true) noexcept {
        if (index < node_count) {
            const gpu::Vec3 clean = detail::vec3_sanitize(pos);
            nodes[index].pos = clean;
            if (reset_velocity || nodes[index].pinned) {
                nodes[index].prev_pos = clean;
            }
        }
    }

    void step(f32 dt) noexcept {
        if (!std::isfinite(dt) || dt <= 0.0f || node_count < 2u) {
            return;
        }

        const f32 dt2 = dt * dt;
        const f32 damp = detail::clamp_f32(damping, 0.0f, 1.0f);
        const gpu::Vec3 accel = detail::vec3_add(
            detail::vec3_sanitize(gravity),
            detail::vec3_sanitize(wind));

        // 1. Verlet integration
        for (usize i = 0u; i < node_count; ++i) {
            if (nodes[i].pinned) {
                nodes[i].prev_pos = nodes[i].pos;
                continue;
            }
            const gpu::Vec3 vel = detail::vec3_scale(detail::vec3_sub(nodes[i].pos, nodes[i].prev_pos), damp);
            nodes[i].prev_pos = nodes[i].pos;
            nodes[i].pos = detail::vec3_add(
                detail::vec3_add(nodes[i].pos, vel),
                detail::vec3_scale(accel, dt2));
        }

        // 2. Iterative distance constraint relaxation
        DistanceJoint seg_joint{};
        seg_joint.rest_length = segment_length;
        seg_joint.stiffness = detail::clamp_f32(stiffness, 0.0f, 1.0f);

        for (u32 iter = 0u; iter < constraint_iterations; ++iter) {
            for (usize i = 0u; i + 1u < node_count; ++i) {
                const f32 inv_a = nodes[i].pinned ? 0.0f : 1.0f;
                const f32 inv_b = nodes[i + 1u].pinned ? 0.0f : 1.0f;
                seg_joint.solve(nodes[i].pos, inv_a, nodes[i + 1u].pos, inv_b);
            }
        }

        // 3. Re-enforce pinned anchors and finite values
        for (usize i = 0u; i < node_count; ++i) {
            nodes[i].pos = detail::vec3_sanitize(nodes[i].pos);
            if (nodes[i].pinned) {
                nodes[i].prev_pos = nodes[i].pos;
            } else {
                nodes[i].prev_pos = detail::vec3_sanitize(nodes[i].prev_pos);
            }
        }
    }

    f32 total_length() const noexcept {
        f32 sum = 0.0f;
        for (usize i = 0u; i + 1u < node_count; ++i) {
            sum += detail::vec3_length(detail::vec3_sub(nodes[i + 1u].pos, nodes[i].pos));
        }
        return sum;
    }

    f32 max_segment_error() const noexcept {
        f32 max_err = 0.0f;
        for (usize i = 0u; i + 1u < node_count; ++i) {
            const f32 len = detail::vec3_length(detail::vec3_sub(nodes[i + 1u].pos, nodes[i].pos));
            const f32 err = std::fabs(len - segment_length);
            if (err > max_err) {
                max_err = err;
            }
        }
        return max_err;
    }

    bool all_finite() const noexcept {
        for (usize i = 0u; i < node_count; ++i) {
            if (!detail::vec3_is_finite(nodes[i].pos) || !detail::vec3_is_finite(nodes[i].prev_pos)) {
                return false;
            }
        }
        return true;
    }
};

using VerletChain = VerletChainT<128u>;

}  // namespace joints

}  // namespace geai
