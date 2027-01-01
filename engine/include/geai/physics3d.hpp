#pragma once

// ============================================================================
// geai/physics3d.hpp — Deterministic 3D Rigid-Body Physics & Queries
// ============================================================================
//
// Coordinate System & Units:
//   - Right-handed, Y-up world space (canonical capsule axis is +Y).
//   - SI units: meters (m), kilograms (kg), seconds (s), radians/sec (rad/s).
//   - Contact normals are canonicalized so body_a < body_b and the normal
//     points from body_a toward body_b.
//
// Memory & Determinism:
//   - Zero heap allocations: all body state lives in Structure-of-Arrays (SoA)
//     buffers allocated from a caller-owned memory::LinearArena.
//   - Per-step solver scratch buffers live in memory::FrameStackAllocator.
//   - Bodies, contacts, and joints are traversed in strictly ascending ID
//     order for bit-identical cross-run determinism (tracked via state_hash()).
//
// step(dt) Execution Pipeline:
//   1. Integrate forces/gravity/torques into linear & angular state
//      (clearing force/torque accumulators afterward).
//   2. Solve active spring joints (Hooke's law + damping) before contacts.
//   3. Broadphase AABB overlap + layer/sleep/static filtering + narrowphase
//      (OBB/AABB/Sphere/Capsule) with trigger-vs-solid contact recording.
//   4. Iterative velocity impulse + Coulomb friction resolution, followed by
//      positional separation and distance joint constraint projection.
//   5. Deterministic auto-sleeping for resting dynamic bodies.
// ============================================================================

#include "geai/memory.hpp"
#include "geai/types.hpp"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace geai::physics3d {

// ============================================================================
// Deterministic 3D Math Primitives
// ============================================================================

struct Vec3 {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(f32 x_, f32 y_, f32 z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(Vec3 rhs) const noexcept { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    constexpr Vec3 operator-(Vec3 rhs) const noexcept { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(f32 s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(f32 s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3& operator+=(Vec3 rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }
    constexpr Vec3& operator-=(Vec3 rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }
    constexpr Vec3& operator*=(f32 s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }
    constexpr Vec3& operator/=(f32 s) noexcept {
        x /= s;
        y /= s;
        z /= s;
        return *this;
    }

    constexpr bool operator==(Vec3 rhs) const noexcept {
        return x == rhs.x && y == rhs.y && z == rhs.z;
    }
    constexpr bool operator!=(Vec3 rhs) const noexcept { return !(*this == rhs); }

    constexpr f32 dot(Vec3 rhs) const noexcept { return x * rhs.x + y * rhs.y + z * rhs.z; }

    constexpr Vec3 cross(Vec3 rhs) const noexcept {
        return {
            y * rhs.z - z * rhs.y,
            z * rhs.x - x * rhs.z,
            x * rhs.y - y * rhs.x,
        };
    }

    constexpr f32 length_sq() const noexcept { return x * x + y * y + z * z; }

    f32 length() const noexcept { return std::sqrt(length_sq()); }

    Vec3 normalized() const noexcept {
        const f32 len_sq = length_sq();
        if (len_sq <= 1e-12f) {
            return {0.0f, 0.0f, 0.0f};
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len, z * inv_len};
    }

    static constexpr Vec3 min(Vec3 a, Vec3 b) noexcept {
        return {
            a.x < b.x ? a.x : b.x,
            a.y < b.y ? a.y : b.y,
            a.z < b.z ? a.z : b.z,
        };
    }

    static constexpr Vec3 max(Vec3 a, Vec3 b) noexcept {
        return {
            a.x > b.x ? a.x : b.x,
            a.y > b.y ? a.y : b.y,
            a.z > b.z ? a.z : b.z,
        };
    }
};

constexpr Vec3 operator*(f32 s, Vec3 v) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

static_assert(std::is_trivially_copyable_v<Vec3>, "Vec3 must be trivially copyable");
static_assert(sizeof(Vec3) == 12, "Vec3 must be 12 bytes");

struct Quat {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 w = 1.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(f32 x_, f32 y_, f32 z_, f32 w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

    static constexpr Quat identity() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }

    static Quat from_axis_angle(Vec3 axis, f32 angle_rad) noexcept {
        const f32 len_sq = axis.length_sq();
        if (len_sq <= 1e-12f) {
            return identity();
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        const f32 half = angle_rad * 0.5f;
        const f32 s = std::sin(half) * inv_len;
        const f32 c = std::cos(half);
        return {axis.x * s, axis.y * s, axis.z * s, c};
    }

    static constexpr Quat multiply(Quat a, Quat b) noexcept {
        return {
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        };
    }

    constexpr Quat operator*(Quat rhs) const noexcept { return multiply(*this, rhs); }

    constexpr Quat conjugate() const noexcept { return {-x, -y, -z, w}; }

    Quat normalized() const noexcept {
        const f32 len_sq = x * x + y * y + z * z + w * w;
        if (len_sq <= 1e-12f) {
            return identity();
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len, z * inv_len, w * inv_len};
    }

    constexpr Vec3 rotate_vec(Vec3 v) const noexcept {
        const Vec3 qv{x, y, z};
        const Vec3 t = 2.0f * qv.cross(v);
        return v + w * t + qv.cross(t);
    }

    static Quat slerp(Quat a, Quat b, f32 t) noexcept {
        f32 d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if (d < 0.0f) {
            b = {-b.x, -b.y, -b.z, -b.w};
            d = -d;
        }
        if (d > 1.0f) {
            d = 1.0f;
        }
        if (d > 0.9995f) {
            const Quat res{
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
                a.w + (b.w - a.w) * t,
            };
            return res.normalized();
        }
        const f32 theta = std::acos(d);
        const f32 sin_theta = std::sin(theta);
        const f32 inv_sin = 1.0f / sin_theta;
        const f32 wa = std::sin((1.0f - t) * theta) * inv_sin;
        const f32 wb = std::sin(t * theta) * inv_sin;
        const Quat res{
            a.x * wa + b.x * wb,
            a.y * wa + b.y * wb,
            a.z * wa + b.z * wb,
            a.w * wa + b.w * wb,
        };
        return res.normalized();
    }
};

static_assert(std::is_trivially_copyable_v<Quat>, "Quat must be trivially copyable");
static_assert(sizeof(Quat) == 16, "Quat must be 16 bytes");

struct AABB3 {
    Vec3 min{};
    Vec3 max{};

    constexpr AABB3() noexcept = default;
    constexpr AABB3(Vec3 min_, Vec3 max_) noexcept : min(min_), max(max_) {}

    static constexpr AABB3 from_center_extents(Vec3 center, Vec3 half_extents) noexcept {
        return {
            {center.x - half_extents.x, center.y - half_extents.y, center.z - half_extents.z},
            {center.x + half_extents.x, center.y + half_extents.y, center.z + half_extents.z},
        };
    }

    constexpr Vec3 center() const noexcept {
        return {(min.x + max.x) * 0.5f, (min.y + max.y) * 0.5f, (min.z + max.z) * 0.5f};
    }

    constexpr Vec3 half_extents() const noexcept {
        return {(max.x - min.x) * 0.5f, (max.y - min.y) * 0.5f, (max.z - min.z) * 0.5f};
    }

    constexpr bool overlaps(const AABB3& other) const noexcept {
        return (min.x <= other.max.x && max.x >= other.min.x) &&
               (min.y <= other.max.y && max.y >= other.min.y) &&
               (min.z <= other.max.z && max.z >= other.min.z);
    }

    constexpr bool contains(Vec3 p) const noexcept {
        return p.x >= min.x && p.x <= max.x &&
               p.y >= min.y && p.y <= max.y &&
               p.z >= min.z && p.z <= max.z;
    }

    constexpr void expand(Vec3 p) noexcept {
        min = Vec3::min(min, p);
        max = Vec3::max(max, p);
    }
};

static_assert(std::is_trivially_copyable_v<AABB3>, "AABB3 must be trivially copyable");
static_assert(sizeof(AABB3) == 24, "AABB3 must be 24 bytes");

struct Sphere {
    Vec3 center{};
    f32 radius = 0.5f;

    constexpr Sphere() noexcept = default;
    constexpr Sphere(Vec3 center_, f32 radius_) noexcept : center(center_), radius(radius_) {}

    constexpr AABB3 bounds() const noexcept {
        return AABB3::from_center_extents(center, {radius, radius, radius});
    }
};

static_assert(std::is_trivially_copyable_v<Sphere>, "Sphere must be trivially copyable");

struct Capsule {
    Vec3 center{};
    f32 radius = 0.5f;
    f32 height = 1.0f;  // Total capsule height along Y axis (>= 2*radius for cylinder segment)

    constexpr Capsule() noexcept = default;
    constexpr Capsule(Vec3 center_, f32 radius_, f32 height_) noexcept
        : center(center_), radius(radius_), height(height_) {}

    constexpr f32 half_segment() const noexcept {
        const f32 hs = height * 0.5f - radius;
        return hs > 0.0f ? hs : 0.0f;
    }

    constexpr Vec3 segment_a() const noexcept {
        return {center.x, center.y - half_segment(), center.z};
    }

    constexpr Vec3 segment_b() const noexcept {
        return {center.x, center.y + half_segment(), center.z};
    }

    constexpr AABB3 bounds() const noexcept {
        const f32 hy = half_segment() + radius;
        return AABB3::from_center_extents(center, {radius, hy, radius});
    }
};

static_assert(std::is_trivially_copyable_v<Capsule>, "Capsule must be trivially copyable");

// ============================================================================
// Physics Body, Contact, Raycast & Character Controller Descriptors
// ============================================================================

inline constexpr u32 kInvalidBody = 0xFFFFFFFFu;

struct BodyHandle3D {
    u32 index = kInvalidBody;
    u32 generation = 0u;

    constexpr bool is_valid() const noexcept { return index != kInvalidBody; }
    constexpr bool operator==(const BodyHandle3D&) const noexcept = default;
};

enum class ShapeType : u8 {
    AABB = 0,
    Sphere = 1,
    Capsule = 2,
};

using ShapeType3D = ShapeType;

struct BodyDesc3D {
    Vec3 pos{};
    Vec3 vel{};
    Vec3 half_extents{0.5f, 0.5f, 0.5f};
    f32 radius = 0.5f;
    f32 height = 1.0f;
    f32 inv_mass = 1.0f;
    f32 restitution = 0.2f;
    f32 friction = 0.4f;
    u32 layer_mask = 1u;
    u32 collide_mask = 0xFFFFFFFFu;
    ShapeType shape = ShapeType::AABB;
    u8 is_static = 0u;
    u8 is_trigger = 0u;
};

// Canonical contact: body_a < body_b; normal points from body_a toward body_b.
struct Contact3D {
    u32 body_a = 0u;
    u32 body_b = 0u;
    Vec3 normal{};
    Vec3 point{};
    f32 penetration = 0.0f;
    f32 impulse = 0.0f;
};

struct RaycastHit3D {
    u32 body = kInvalidBody;
    Vec3 point{};
    Vec3 normal{};
    f32 distance = 0.0f;
    bool hit = false;
};

struct MoveSlideResult {
    Vec3 pos{};
    Vec3 vel{};
    Vec3 ground_normal{};
    bool grounded = false;
};

struct Joint3D {
    u32 id = 0u;
    u32 body_a = 0u;
    u32 body_b = 0u;
    f32 anchor_a[3] = {0.0f, 0.0f, 0.0f};
    f32 anchor_b[3] = {0.0f, 0.0f, 0.0f};
    f32 rest_length = 0.0f;
    f32 stiffness = 0.0f;
    f32 damping = 0.0f;
    u32 kind = 0u;  // 0 = distance, 1 = spring, 2 = fixed, 3 = hinge, 4 = slider
    u8 active = 0u;
    f32 axis[3] = {0.0f, 1.0f, 0.0f};
    f32 min_limit = 1.0f;   // when min_limit > max_limit, limits are disabled/free
    f32 max_limit = -1.0f;
    f32 motor_speed = 0.0f;
    f32 max_motor_force = 0.0f;
};

static_assert(std::is_trivially_copyable_v<Joint3D>, "Joint3D must be trivially copyable");

struct SphereCastHit3D {
    bool hit = false;
    u32 body_id = 0u;
    f32 distance = 0.0f;
    f32 hx = 0.0f, hy = 0.0f, hz = 0.0f;
    f32 nx = 0.0f, ny = 1.0f, nz = 0.0f;
};

// ============================================================================
// Deterministic 3D Physics World (Zero Heap Allocations, SoA in LinearArena)
// ============================================================================

class PhysicsWorld3D {
public:
    static constexpr u32 kMaxLastStepContacts = 512u;
    static constexpr u32 kMaxJoints = 256u;
    static constexpr f32 kSleepLinearVelSq = 0.01f;
    static constexpr f32 kSleepAngularVelSq = 0.01f;
    static constexpr f32 kSleepTimeThreshold = 0.5f;

    PhysicsWorld3D() noexcept = default;

    bool init(u32 max_bodies, memory::LinearArena& arena) noexcept {
        if (max_bodies == 0u || !arena.is_initialized()) {
            return false;
        }
        const usize n = static_cast<usize>(max_bodies);

        pos_x_ = arena.alloc_array<f32>(n);
        pos_y_ = arena.alloc_array<f32>(n);
        pos_z_ = arena.alloc_array<f32>(n);
        vel_x_ = arena.alloc_array<f32>(n);
        vel_y_ = arena.alloc_array<f32>(n);
        vel_z_ = arena.alloc_array<f32>(n);
        rot_x_ = arena.alloc_array<f32>(n);
        rot_y_ = arena.alloc_array<f32>(n);
        rot_z_ = arena.alloc_array<f32>(n);
        rot_w_ = arena.alloc_array<f32>(n);
        ang_vel_x_ = arena.alloc_array<f32>(n);
        ang_vel_y_ = arena.alloc_array<f32>(n);
        ang_vel_z_ = arena.alloc_array<f32>(n);
        force_x_ = arena.alloc_array<f32>(n);
        force_y_ = arena.alloc_array<f32>(n);
        force_z_ = arena.alloc_array<f32>(n);
        torque_x_ = arena.alloc_array<f32>(n);
        torque_y_ = arena.alloc_array<f32>(n);
        torque_z_ = arena.alloc_array<f32>(n);
        inv_inertia_x_ = arena.alloc_array<f32>(n);
        inv_inertia_y_ = arena.alloc_array<f32>(n);
        inv_inertia_z_ = arena.alloc_array<f32>(n);
        hx_ = arena.alloc_array<f32>(n);
        hy_ = arena.alloc_array<f32>(n);
        hz_ = arena.alloc_array<f32>(n);
        radius_ = arena.alloc_array<f32>(n);
        height_ = arena.alloc_array<f32>(n);
        inv_mass_ = arena.alloc_array<f32>(n);
        restitution_ = arena.alloc_array<f32>(n);
        friction_ = arena.alloc_array<f32>(n);
        layer_mask_ = arena.alloc_array<u32>(n);
        collide_mask_ = arena.alloc_array<u32>(n);
        shape_ = arena.alloc_array<u8>(n);
        is_static_ = arena.alloc_array<u8>(n);
        is_trigger_ = arena.alloc_array<u8>(n);
        is_kinematic_ = arena.alloc_array<u8>(n);
        enable_ccd_ = arena.alloc_array<u8>(n);
        gravity_scale_ = arena.alloc_array<f32>(n);
        sleeping_ = arena.alloc_array<u8>(n);
        sleep_timer_ = arena.alloc_array<f32>(n);
        active_ = arena.alloc_array<u8>(n);
        free_list_ = arena.alloc_array<u32>(n);
        generation_ = arena.alloc_array<u32>(n);

        if (!pos_x_ || !pos_y_ || !pos_z_ || !vel_x_ || !vel_y_ || !vel_z_ ||
            !rot_x_ || !rot_y_ || !rot_z_ || !rot_w_ ||
            !ang_vel_x_ || !ang_vel_y_ || !ang_vel_z_ ||
            !force_x_ || !force_y_ || !force_z_ ||
            !torque_x_ || !torque_y_ || !torque_z_ ||
            !inv_inertia_x_ || !inv_inertia_y_ || !inv_inertia_z_ ||
            !hx_ || !hy_ || !hz_ || !radius_ || !height_ || !inv_mass_ ||
            !restitution_ || !friction_ || !layer_mask_ || !collide_mask_ ||
            !shape_ || !is_static_ || !is_trigger_ ||
            !is_kinematic_ || !enable_ccd_ || !gravity_scale_ ||
            !sleeping_ || !sleep_timer_ ||
            !active_ || !free_list_ || !generation_) {
            capacity_ = 0u;
            high_water_ = 0u;
            active_count_ = 0u;
            free_count_ = 0u;
            last_step_contact_count_ = 0u;
            return false;
        }

        std::memset(force_x_, 0, n * sizeof(f32));
        std::memset(force_y_, 0, n * sizeof(f32));
        std::memset(force_z_, 0, n * sizeof(f32));
        std::memset(torque_x_, 0, n * sizeof(f32));
        std::memset(torque_y_, 0, n * sizeof(f32));
        std::memset(torque_z_, 0, n * sizeof(f32));
        std::memset(is_kinematic_, 0, n);
        std::memset(enable_ccd_, 0, n);
        for (usize i = 0u; i < n; ++i) {
            gravity_scale_[i] = 1.0f;
        }
        std::memset(active_, 0, n);
        std::memset(sleeping_, 0, n);
        std::memset(sleep_timer_, 0, n * sizeof(f32));
        std::memset(generation_, 0, n * sizeof(u32));
        std::memset(joints_, 0, sizeof(joints_));
        clear_terrain_heightmap();
        next_joint_id_ = 1u;
        capacity_ = max_bodies;
        high_water_ = 0u;
        active_count_ = 0u;
        free_count_ = 0u;
        last_step_contact_count_ = 0u;
        return true;
    }

    void clear() noexcept {
        if (capacity_ > 0u && active_ != nullptr) {
            const usize n = static_cast<usize>(capacity_);
            std::memset(force_x_, 0, n * sizeof(f32));
            std::memset(force_y_, 0, n * sizeof(f32));
            std::memset(force_z_, 0, n * sizeof(f32));
            std::memset(torque_x_, 0, n * sizeof(f32));
            std::memset(torque_y_, 0, n * sizeof(f32));
            std::memset(torque_z_, 0, n * sizeof(f32));
            std::memset(is_kinematic_, 0, n);
            std::memset(enable_ccd_, 0, n);
            for (usize i = 0u; i < n; ++i) {
                gravity_scale_[i] = 1.0f;
            }
            std::memset(active_, 0, n);
            std::memset(sleeping_, 0, n);
            std::memset(sleep_timer_, 0, n * sizeof(f32));
        }
        std::memset(joints_, 0, sizeof(joints_));
        clear_terrain_heightmap();
        next_joint_id_ = 1u;
        high_water_ = 0u;
        active_count_ = 0u;
        free_count_ = 0u;
        last_step_contact_count_ = 0u;
    }

    u32 add_body(const BodyDesc3D& desc) noexcept {
        if (capacity_ == 0u) {
            return kInvalidBody;
        }
        u32 id = kInvalidBody;
        if (free_count_ > 0u) {
            id = free_list_[--free_count_];
        } else if (high_water_ < capacity_) {
            id = high_water_++;
        } else {
            return kInvalidBody;
        }

        pos_x_[id] = std::isfinite(desc.pos.x) ? desc.pos.x : 0.0f;
        pos_y_[id] = std::isfinite(desc.pos.y) ? desc.pos.y : 0.0f;
        pos_z_[id] = std::isfinite(desc.pos.z) ? desc.pos.z : 0.0f;
        vel_x_[id] = std::isfinite(desc.vel.x) ? desc.vel.x : 0.0f;
        vel_y_[id] = std::isfinite(desc.vel.y) ? desc.vel.y : 0.0f;
        vel_z_[id] = std::isfinite(desc.vel.z) ? desc.vel.z : 0.0f;
        rot_x_[id] = 0.0f;
        rot_y_[id] = 0.0f;
        rot_z_[id] = 0.0f;
        rot_w_[id] = 1.0f;
        ang_vel_x_[id] = 0.0f;
        ang_vel_y_[id] = 0.0f;
        ang_vel_z_[id] = 0.0f;
        force_x_[id] = 0.0f;
        force_y_[id] = 0.0f;
        force_z_[id] = 0.0f;
        torque_x_[id] = 0.0f;
        torque_y_[id] = 0.0f;
        torque_z_[id] = 0.0f;
        hx_[id] = (std::isfinite(desc.half_extents.x) && desc.half_extents.x > 0.0f) ? desc.half_extents.x : 0.001f;
        hy_[id] = (std::isfinite(desc.half_extents.y) && desc.half_extents.y > 0.0f) ? desc.half_extents.y : 0.001f;
        hz_[id] = (std::isfinite(desc.half_extents.z) && desc.half_extents.z > 0.0f) ? desc.half_extents.z : 0.001f;
        radius_[id] = (std::isfinite(desc.radius) && desc.radius > 0.0f) ? desc.radius : 0.001f;
        height_[id] = (std::isfinite(desc.height) && desc.height > 0.0f) ? desc.height : 0.001f;
        inv_mass_[id] = (desc.is_static != 0u || !std::isfinite(desc.inv_mass) || desc.inv_mass <= 0.0f) ? 0.0f : desc.inv_mass;
        if (inv_mass_[id] <= 0.0f) {
            inv_inertia_x_[id] = 0.0f;
            inv_inertia_y_[id] = 0.0f;
            inv_inertia_z_[id] = 0.0f;
        } else if (desc.shape == ShapeType::Sphere) {
            const f32 r = radius_[id];
            const f32 inv_i = (2.5f * inv_mass_[id]) / (r * r);
            inv_inertia_x_[id] = inv_i;
            inv_inertia_y_[id] = inv_i;
            inv_inertia_z_[id] = inv_i;
        } else if (desc.shape == ShapeType::Capsule) {
            const f32 r = radius_[id];
            const f32 h = height_[id];
            const f32 inv_xz = (12.0f * inv_mass_[id]) / (3.0f * r * r + h * h);
            const f32 inv_y = (2.5f * inv_mass_[id]) / (r * r);
            inv_inertia_x_[id] = inv_xz;
            inv_inertia_y_[id] = inv_y;
            inv_inertia_z_[id] = inv_xz;
        } else {
            const f32 w = 2.0f * hx_[id];
            const f32 h = 2.0f * hy_[id];
            const f32 d = 2.0f * hz_[id];
            inv_inertia_x_[id] = (12.0f * inv_mass_[id]) / (h * h + d * d);
            inv_inertia_y_[id] = (12.0f * inv_mass_[id]) / (w * w + d * d);
            inv_inertia_z_[id] = (12.0f * inv_mass_[id]) / (w * w + h * h);
        }
        restitution_[id] = std::isfinite(desc.restitution) ? clamp_f32(desc.restitution, 0.0f, 1.0f) : 0.0f;
        friction_[id] = (std::isfinite(desc.friction) && desc.friction > 0.0f) ? desc.friction : 0.0f;
        layer_mask_[id] = desc.layer_mask;
        collide_mask_[id] = desc.collide_mask;
        shape_[id] = static_cast<u8>(desc.shape);
        is_static_[id] = desc.is_static != 0u ? 1u : 0u;
        is_trigger_[id] = desc.is_trigger != 0u ? 1u : 0u;
        is_kinematic_[id] = 0u;
        enable_ccd_[id] = 0u;
        gravity_scale_[id] = 1.0f;
        sleeping_[id] = 0u;
        sleep_timer_[id] = 0.0f;
        active_[id] = 1u;
        ++active_count_;
        return id;
    }

    void remove_body(u32 id) noexcept {
        if (id >= high_water_ || active_[id] == 0u) {
            return;
        }
        wake_overlapping_sleepers(body_aabb(id), id);
        for (u32 j = 0u; j < kMaxJoints; ++j) {
            if (joints_[j].active != 0u && (joints_[j].body_a == id || joints_[j].body_b == id)) {
                joints_[j].active = 0u;
            }
        }
        force_x_[id] = 0.0f;
        force_y_[id] = 0.0f;
        force_z_[id] = 0.0f;
        torque_x_[id] = 0.0f;
        torque_y_[id] = 0.0f;
        torque_z_[id] = 0.0f;
        is_kinematic_[id] = 0u;
        enable_ccd_[id] = 0u;
        gravity_scale_[id] = 1.0f;
        active_[id] = 0u;
        ++generation_[id];
        free_list_[free_count_++] = id;
        --active_count_;
    }

    bool is_active(u32 id) const noexcept {
        return id < high_water_ && active_[id] != 0u;
    }

    // Generational handle API (prevents ABA / stale-ID aliasing across slot reuse).
    // Raw slot add_body()/remove_body() remain supported for callers that index dense layers.
    u32 body_generation(u32 id) const noexcept {
        return (id < high_water_ && generation_ != nullptr) ? generation_[id] : 0u;
    }

    BodyHandle3D make_handle(u32 id) const noexcept {
        if (!is_active(id)) {
            return BodyHandle3D{};
        }
        return BodyHandle3D{id, generation_[id]};
    }

    BodyHandle3D add_body_handle(const BodyDesc3D& desc) noexcept {
        const u32 id = add_body(desc);
        return (id == kInvalidBody) ? BodyHandle3D{} : BodyHandle3D{id, generation_[id]};
    }

    bool is_handle_active(BodyHandle3D h) const noexcept {
        return h.index < high_water_ && active_[h.index] != 0u && generation_[h.index] == h.generation;
    }

    bool remove_body_handle(BodyHandle3D h) noexcept {
        if (!is_handle_active(h)) {
            return false;
        }
        remove_body(h.index);
        return true;
    }

    u32 capacity() const noexcept { return capacity_; }
    u32 active_count() const noexcept { return active_count_; }

    Vec3 position(u32 id) const noexcept {
        if (!is_active(id)) {
            return {};
        }
        return {pos_x_[id], pos_y_[id], pos_z_[id]};
    }

    Vec3 velocity(u32 id) const noexcept {
        if (!is_active(id)) {
            return {};
        }
        return {vel_x_[id], vel_y_[id], vel_z_[id]};
    }

    void set_position(u32 id, Vec3 p) noexcept {
        if (!is_active(id)) {
            return;
        }
        wake_overlapping_sleepers(body_aabb(id), id);
        pos_x_[id] = p.x;
        pos_y_[id] = p.y;
        pos_z_[id] = p.z;
    }

    void set_velocity(u32 id, Vec3 v) noexcept {
        if (!is_active(id)) {
            return;
        }
        wake_overlapping_sleepers(body_aabb(id), id);
        vel_x_[id] = v.x;
        vel_y_[id] = v.y;
        vel_z_[id] = v.z;
        if (v.length_sq() > 1e-8f) {
            sleeping_[id] = 0u;
            sleep_timer_[id] = 0.0f;
        }
    }

    Quat orientation(u32 id) const noexcept {
        if (!is_active(id)) {
            return Quat::identity();
        }
        return {rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
    }

    void set_orientation(u32 id, Quat q) noexcept {
        if (!is_active(id)) {
            return;
        }
        const Quat nq = q.normalized();
        rot_x_[id] = nq.x;
        rot_y_[id] = nq.y;
        rot_z_[id] = nq.z;
        rot_w_[id] = nq.w;
    }

    Vec3 angular_velocity(u32 id) const noexcept {
        if (!is_active(id)) {
            return {};
        }
        return {ang_vel_x_[id], ang_vel_y_[id], ang_vel_z_[id]};
    }

    void set_angular_velocity(u32 id, Vec3 w) noexcept {
        if (!is_active(id)) {
            return;
        }
        ang_vel_x_[id] = w.x;
        ang_vel_y_[id] = w.y;
        ang_vel_z_[id] = w.z;
        if (w.length_sq() > 1e-8f) {
            sleeping_[id] = 0u;
            sleep_timer_[id] = 0.0f;
        }
    }

    Vec3 inv_inertia_local(u32 id) const noexcept {
        if (!is_active(id)) {
            return {};
        }
        return {inv_inertia_x_[id], inv_inertia_y_[id], inv_inertia_z_[id]};
    }

    bool is_sleeping(u32 id) const noexcept {
        if (!is_active(id)) {
            return false;
        }
        return sleeping_[id] != 0u;
    }

    void set_sleeping(u32 id, bool sleep) noexcept {
        if (!is_active(id)) {
            return;
        }
        if (sleep) {
            sleeping_[id] = 1u;
            sleep_timer_[id] = kSleepTimeThreshold;
            vel_x_[id] = 0.0f;
            vel_y_[id] = 0.0f;
            vel_z_[id] = 0.0f;
            ang_vel_x_[id] = 0.0f;
            ang_vel_y_[id] = 0.0f;
            ang_vel_z_[id] = 0.0f;
        } else {
            sleeping_[id] = 0u;
            sleep_timer_[id] = 0.0f;
        }
    }

    bool get_body_vel(u32 body_id, f32& out_vx, f32& out_vy, f32& out_vz) const noexcept {
        if (!is_active(body_id)) {
            return false;
        }
        out_vx = vel_x_[body_id];
        out_vy = vel_y_[body_id];
        out_vz = vel_z_[body_id];
        return true;
    }

    bool set_body_pos(u32 body_id, f32 x, f32 y, f32 z) noexcept {
        if (!is_active(body_id) ||
            !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            return false;
        }
        pos_x_[body_id] = x;
        pos_y_[body_id] = y;
        pos_z_[body_id] = z;
        if (is_static_[body_id] == 0u && inv_mass_[body_id] > 0.0f) {
            sleeping_[body_id] = 0u;
            sleep_timer_[body_id] = 0.0f;
        }
        return true;
    }

    bool add_force(u32 body_id, f32 force_x, f32 force_y, f32 force_z) noexcept {
        if (!is_active(body_id) || is_static_[body_id] != 0u || is_kinematic_[body_id] != 0u ||
            inv_mass_[body_id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(force_x) || !std::isfinite(force_y) || !std::isfinite(force_z)) {
            return false;
        }
        force_x_[body_id] += force_x;
        force_y_[body_id] += force_y;
        force_z_[body_id] += force_z;
        if (force_x != 0.0f || force_y != 0.0f || force_z != 0.0f) {
            sleeping_[body_id] = 0u;
            sleep_timer_[body_id] = 0.0f;
        }
        return true;
    }

    bool add_torque(u32 body_id, f32 torque_x, f32 torque_y, f32 torque_z) noexcept {
        if (!is_active(body_id) || is_static_[body_id] != 0u || is_kinematic_[body_id] != 0u ||
            inv_mass_[body_id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(torque_x) || !std::isfinite(torque_y) || !std::isfinite(torque_z)) {
            return false;
        }
        torque_x_[body_id] += torque_x;
        torque_y_[body_id] += torque_y;
        torque_z_[body_id] += torque_z;
        if (torque_x != 0.0f || torque_y != 0.0f || torque_z != 0.0f) {
            sleeping_[body_id] = 0u;
            sleep_timer_[body_id] = 0.0f;
        }
        return true;
    }

    bool apply_impulse_at_point(u32 body_id, Vec3 impulse, Vec3 world_point) noexcept {
        if (!is_active(body_id) || is_static_[body_id] != 0u || is_kinematic_[body_id] != 0u ||
            inv_mass_[body_id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(impulse.x) || !std::isfinite(impulse.y) || !std::isfinite(impulse.z) ||
            !std::isfinite(world_point.x) || !std::isfinite(world_point.y) || !std::isfinite(world_point.z)) {
            return false;
        }
        sleeping_[body_id] = 0u;
        sleep_timer_[body_id] = 0.0f;

        const f32 inv_mass = inv_mass_[body_id];
        vel_x_[body_id] += impulse.x * inv_mass;
        vel_y_[body_id] += impulse.y * inv_mass;
        vel_z_[body_id] += impulse.z * inv_mass;

        const Vec3 lever_arm{
            world_point.x - pos_x_[body_id],
            world_point.y - pos_y_[body_id],
            world_point.z - pos_z_[body_id],
        };
        const Vec3 delta_ang_vel = inv_inertia_mul(body_id, lever_arm.cross(impulse));
        ang_vel_x_[body_id] += delta_ang_vel.x;
        ang_vel_y_[body_id] += delta_ang_vel.y;
        ang_vel_z_[body_id] += delta_ang_vel.z;
        return true;
    }

    bool set_body_material(u32 body_id, f32 friction, f32 restitution) noexcept {
        if (!is_active(body_id) || !std::isfinite(friction) || !std::isfinite(restitution)) {
            return false;
        }
        friction_[body_id] = clamp_f32(friction, 0.0f, 2.0f);
        restitution_[body_id] = clamp_f32(restitution, 0.0f, 1.0f);
        return true;
    }

    bool set_body_filter(u32 body_id, u32 layer_mask, u32 collide_mask, bool is_trigger) noexcept {
        if (!is_active(body_id)) {
            return false;
        }
        layer_mask_[body_id] = layer_mask;
        collide_mask_[body_id] = collide_mask;
        is_trigger_[body_id] = is_trigger ? 1u : 0u;
        return true;
    }

    bool set_body_flags(u32 body_id, bool is_kinematic, bool enable_ccd, f32 gravity_scale) noexcept {
        if (!is_active(body_id) || !std::isfinite(gravity_scale)) {
            return false;
        }
        is_kinematic_[body_id] = is_kinematic ? 1u : 0u;
        enable_ccd_[body_id] = enable_ccd ? 1u : 0u;
        gravity_scale_[body_id] = clamp_f32(gravity_scale, -10.0f, 10.0f);
        if (is_static_[body_id] == 0u) {
            sleeping_[body_id] = 0u;
            sleep_timer_[body_id] = 0.0f;
        }
        return true;
    }

    bool is_kinematic(u32 body_id) const noexcept {
        return is_active(body_id) && is_kinematic_[body_id] != 0u;
    }

    bool is_trigger_body(u32 body_id) const noexcept {
        return is_active(body_id) && is_trigger_[body_id] != 0u;
    }

    ShapeType3D body_shape(u32 body_id) const noexcept {
        return is_active(body_id) ? static_cast<ShapeType3D>(shape_[body_id]) : ShapeType3D::AABB;
    }

    bool get_body_extents(u32 body_id, f32& out_hx, f32& out_hy, f32& out_hz) const noexcept {
        if (!is_active(body_id)) {
            return false;
        }
        out_hx = hx_[body_id];
        out_hy = hy_[body_id];
        out_hz = hz_[body_id];
        return true;
    }

    f32 body_radius(u32 body_id) const noexcept {
        return is_active(body_id) ? radius_[body_id] : 0.0f;
    }

    f32 body_half_height(u32 body_id) const noexcept {
        return is_active(body_id) ? (height_[body_id] * 0.5f) : 0.0f;
    }

    void set_terrain_heightmap(const f32* heights, u32 grid_x, u32 grid_z, f32 cell_size) noexcept {
        if (heights == nullptr || grid_x < 2u || grid_z < 2u ||
            !std::isfinite(cell_size) || cell_size <= 1e-5f) {
            clear_terrain_heightmap();
            return;
        }
        terrain_heights_ = heights;
        terrain_grid_x_ = grid_x;
        terrain_grid_z_ = grid_z;
        terrain_cell_size_ = cell_size;
    }

    void clear_terrain_heightmap() noexcept {
        terrain_heights_ = nullptr;
        terrain_grid_x_ = 0u;
        terrain_grid_z_ = 0u;
        terrain_cell_size_ = 1.0f;
    }

    u32 add_joint(const Joint3D& desc) noexcept {
        if (!is_active(desc.body_a) || !is_active(desc.body_b) || desc.body_a == desc.body_b) {
            return 0u;
        }
        if (desc.kind > 4u ||
            !std::isfinite(desc.rest_length) || !std::isfinite(desc.stiffness) || !std::isfinite(desc.damping) ||
            !std::isfinite(desc.anchor_a[0]) || !std::isfinite(desc.anchor_a[1]) || !std::isfinite(desc.anchor_a[2]) ||
            !std::isfinite(desc.anchor_b[0]) || !std::isfinite(desc.anchor_b[1]) || !std::isfinite(desc.anchor_b[2]) ||
            !std::isfinite(desc.axis[0]) || !std::isfinite(desc.axis[1]) || !std::isfinite(desc.axis[2]) ||
            !std::isfinite(desc.min_limit) || !std::isfinite(desc.max_limit) ||
            !std::isfinite(desc.motor_speed) || !std::isfinite(desc.max_motor_force)) {
            return 0u;
        }
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            if (joints_[i].active == 0u) {
                Joint3D j = desc;
                if (next_joint_id_ == 0u) {
                    next_joint_id_ = 1u;
                }
                j.id = next_joint_id_++;
                j.active = 1u;
                joints_[i] = j;
                return j.id;
            }
        }
        return 0u;
    }

    u32 max_joints() const noexcept { return kMaxJoints; }

    const Joint3D* joint_at(u32 index) const noexcept {
        return (index < kMaxJoints) ? &joints_[index] : nullptr;
    }

    bool remove_joint(u32 joint_id) noexcept {
        if (joint_id == 0u) {
            return false;
        }
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            if (joints_[i].active != 0u && joints_[i].id == joint_id) {
                joints_[i].active = 0u;
                return true;
            }
        }
        return false;
    }

    u32 active_joint_count() const noexcept {
        u32 count = 0u;
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            if (joints_[i].active != 0u) {
                ++count;
            }
        }
        return count;
    }

    u32 last_step_contact_count() const noexcept { return last_step_contact_count_; }

    const Contact3D* last_step_contacts() const noexcept { return last_step_contacts_; }

    u32 poll_contacts(Contact3D* out_contacts, u32 max_contacts) const noexcept {
        if (out_contacts == nullptr || max_contacts == 0u) {
            return 0u;
        }
        const u32 count = last_step_contact_count_ < max_contacts ? last_step_contact_count_ : max_contacts;
        if (count > 0u) {
            std::memcpy(out_contacts, last_step_contacts_, static_cast<usize>(count) * sizeof(Contact3D));
        }
        return count;
    }

    AABB3 body_aabb(u32 id) const noexcept {
        if (!is_active(id)) {
            return {};
        }
        const Vec3 p{pos_x_[id], pos_y_[id], pos_z_[id]};
        switch (static_cast<ShapeType>(shape_[id])) {
            case ShapeType::Sphere:
                return Sphere{p, radius_[id]}.bounds();
            case ShapeType::Capsule:
                return Capsule{p, radius_[id], height_[id]}.bounds();
            case ShapeType::AABB:
            default: {
                if (is_rotated(id)) {
                    const OBB3DData obb = make_obb(id);
                    const Vec3 he{
                        std::fabs(obb.axes[0].x) * obb.half_extents[0] +
                            std::fabs(obb.axes[1].x) * obb.half_extents[1] +
                            std::fabs(obb.axes[2].x) * obb.half_extents[2],
                        std::fabs(obb.axes[0].y) * obb.half_extents[0] +
                            std::fabs(obb.axes[1].y) * obb.half_extents[1] +
                            std::fabs(obb.axes[2].y) * obb.half_extents[2],
                        std::fabs(obb.axes[0].z) * obb.half_extents[0] +
                            std::fabs(obb.axes[1].z) * obb.half_extents[1] +
                            std::fabs(obb.axes[2].z) * obb.half_extents[2],
                    };
                    return AABB3::from_center_extents(p, he);
                }
                return AABB3::from_center_extents(p, {hx_[id], hy_[id], hz_[id]});
            }
        }
    }

    u32 step(memory::FrameStackAllocator& scratch,
             f32 dt,
             Vec3 gravity,
             Contact3D* out_contacts,
             u32 max_contacts) noexcept {
        last_step_contact_count_ = 0u;
        if (capacity_ == 0u || active_count_ == 0u || !std::isfinite(dt) || dt <= 0.0f ||
            !std::isfinite(gravity.x) || !std::isfinite(gravity.y) || !std::isfinite(gravity.z)) {
            return 0u;
        }

        memory::ScopedFrameMark frame_mark(scratch);

        u32* active_ids = scratch.alloc_array<u32>(active_count_);
        AABB3* bounds = scratch.alloc_array<AABB3>(active_count_);
        if (!active_ids || !bounds) {
            return 0u;
        }

        // Gather active IDs in strictly ascending deterministic order and integrate dynamic/kinematic bodies.
        u32 active_body_count = 0u;
        for (u32 body_id = 0u; body_id < high_water_; ++body_id) {
            if (active_[body_id] == 0u) {
                continue;
            }
            if (is_kinematic_[body_id] != 0u) {
                // Kinematic bodies move by prescribed velocity and ignore gravity, forces, and torques.
                pos_x_[body_id] += vel_x_[body_id] * dt;
                pos_y_[body_id] += vel_y_[body_id] * dt;
                pos_z_[body_id] += vel_z_[body_id] * dt;
            } else if (is_static_[body_id] == 0u && inv_mass_[body_id] > 0.0f && sleeping_[body_id] == 0u) {
                const f32 inv_mass = inv_mass_[body_id];
                const f32 grav_scale = gravity_scale_[body_id];
                vel_x_[body_id] += (gravity.x * grav_scale + force_x_[body_id] * inv_mass) * dt;
                vel_y_[body_id] += (gravity.y * grav_scale + force_y_[body_id] * inv_mass) * dt;
                vel_z_[body_id] += (gravity.z * grav_scale + force_z_[body_id] * inv_mass) * dt;

                bool ccd_clamped = false;
                if (enable_ccd_[body_id] != 0u) {
                    const Vec3 body_vel{vel_x_[body_id], vel_y_[body_id], vel_z_[body_id]};
                    const f32 speed = body_vel.length();
                    const f32 step_dist = speed * dt;
                    const f32 min_extent = min_body_extent(body_id);
                    // Only sweep when travel exceeds 45% of the thinnest body dimension to avoid unnecessary casts.
                    if (step_dist > 0.45f * min_extent && step_dist > 1e-4f) {
                        const Vec3 vel_dir = body_vel * (1.0f / speed);
                        const f32 raw_radius = (static_cast<ShapeType>(shape_[body_id]) == ShapeType::AABB)
                            ? min_extent
                            : radius_[body_id];
                        const f32 ccd_radius = raw_radius > 1e-3f ? raw_radius : 1e-3f;
                        const SphereCastHit3D ccd_hit = sphere_cast_filtered(
                            pos_x_[body_id], pos_y_[body_id], pos_z_[body_id],
                            vel_dir.x, vel_dir.y, vel_dir.z,
                            ccd_radius, step_dist, collide_mask_[body_id],
                            body_id, true);
                        if (ccd_hit.hit) {
                            ccd_clamped = true;
                            pos_x_[body_id] += vel_dir.x * ccd_hit.distance;
                            pos_y_[body_id] += vel_dir.y * ccd_hit.distance;
                            pos_z_[body_id] += vel_dir.z * ccd_hit.distance;

                            const Vec3 hit_normal{ccd_hit.nx, ccd_hit.ny, ccd_hit.nz};
                            const f32 vel_along_n = body_vel.dot(hit_normal);
                            if (vel_along_n < 0.0f) {
                                const f32 raw_e = restitution_[body_id] > restitution_[ccd_hit.body_id]
                                    ? restitution_[body_id]
                                    : restitution_[ccd_hit.body_id];
                                const f32 e = (-vel_along_n >= 0.05f) ? raw_e : 0.0f;
                                const Vec3 bounced_vel = body_vel - hit_normal * ((1.0f + e) * vel_along_n);
                                vel_x_[body_id] = bounced_vel.x;
                                vel_y_[body_id] = bounced_vel.y;
                                vel_z_[body_id] = bounced_vel.z;
                            }

                            if (last_step_contact_count_ < kMaxLastStepContacts) {
                                Contact3D ccd_contact{};
                                if (body_id < ccd_hit.body_id) {
                                    ccd_contact.body_a = body_id;
                                    ccd_contact.body_b = ccd_hit.body_id;
                                    ccd_contact.normal = -hit_normal;
                                } else {
                                    ccd_contact.body_a = ccd_hit.body_id;
                                    ccd_contact.body_b = body_id;
                                    ccd_contact.normal = hit_normal;
                                }
                                ccd_contact.point = {ccd_hit.hx, ccd_hit.hy, ccd_hit.hz};
                                ccd_contact.penetration = 0.0f;
                                ccd_contact.impulse = (vel_along_n < 0.0f) ? (-vel_along_n / inv_mass) : 0.0f;
                                last_step_contacts_[last_step_contact_count_++] = ccd_contact;
                            }
                        }
                    }
                }
                if (!ccd_clamped) {
                    pos_x_[body_id] += vel_x_[body_id] * dt;
                    pos_y_[body_id] += vel_y_[body_id] * dt;
                    pos_z_[body_id] += vel_z_[body_id] * dt;
                }

                const f32 torque_x = torque_x_[body_id];
                const f32 torque_y = torque_y_[body_id];
                const f32 torque_z = torque_z_[body_id];
                if (torque_x != 0.0f || torque_y != 0.0f || torque_z != 0.0f) {
                    const Vec3 delta_ang_vel = inv_inertia_mul(body_id, {torque_x, torque_y, torque_z});
                    ang_vel_x_[body_id] += delta_ang_vel.x * dt;
                    ang_vel_y_[body_id] += delta_ang_vel.y * dt;
                    ang_vel_z_[body_id] += delta_ang_vel.z * dt;
                }

                const f32 omega_x = ang_vel_x_[body_id];
                const f32 omega_y = ang_vel_y_[body_id];
                const f32 omega_z = ang_vel_z_[body_id];
                if (omega_x != 0.0f || omega_y != 0.0f || omega_z != 0.0f) {
                    // Exponential-map first-order step for unit quaternion orientation:
                    //   q_next = normalize(q + 0.5 * (0, omega) * q * dt)
                    // where (omega_x, omega_y, omega_z, 0) is the pure world-space angular
                    // velocity quaternion. Re-normalizing prevents radial drift over long runs.
                    const Quat body_rot{rot_x_[body_id], rot_y_[body_id], rot_z_[body_id], rot_w_[body_id]};
                    const Quat omega_quat{omega_x, omega_y, omega_z, 0.0f};
                    const Quat quat_derivative = omega_quat * body_rot;
                    const f32 half_dt = 0.5f * dt;
                    const Quat next_rot = Quat{
                        body_rot.x + quat_derivative.x * half_dt,
                        body_rot.y + quat_derivative.y * half_dt,
                        body_rot.z + quat_derivative.z * half_dt,
                        body_rot.w + quat_derivative.w * half_dt,
                    }.normalized();
                    rot_x_[body_id] = next_rot.x;
                    rot_y_[body_id] = next_rot.y;
                    rot_z_[body_id] = next_rot.z;
                    rot_w_[body_id] = next_rot.w;
                }
            }
            force_x_[body_id] = 0.0f;
            force_y_[body_id] = 0.0f;
            force_z_[body_id] = 0.0f;
            torque_x_[body_id] = 0.0f;
            torque_y_[body_id] = 0.0f;
            torque_z_[body_id] = 0.0f;
            active_ids[active_body_count] = body_id;
            bounds[active_body_count] = body_aabb(body_id);
            ++active_body_count;
        }

        // Solve active spring joints (Hooke's law + damping) deterministically before collision detection.
        solve_joints_spring(dt);

        // Refresh bounds after spring forces (sleeping bodies may have woken, positions unchanged here).
        // Allocate temporary solver contact buffer in scratch, reserving alignment slack
        // (up to 64 bytes per allocation) so all arrays fit cleanly.
        constexpr usize kAlignSlack = 4u * kCacheLineSize;
        const usize remaining = scratch.remaining_bytes();
        const usize per_contact_bytes = sizeof(Contact3D) + sizeof(u32) + 2u * sizeof(f32);
        const usize usable = (remaining > kAlignSlack) ? (remaining - kAlignSlack) : 0u;
        const usize max_solver_cap_usize = usable / per_contact_bytes;
        const u32 solver_cap =
            max_solver_cap_usize > 4096u ? 4096u : static_cast<u32>(max_solver_cap_usize);
        Contact3D* solver_contacts =
            solver_cap > 0u ? scratch.alloc_array<Contact3D>(solver_cap) : nullptr;
        u32* solver_out_idx =
            solver_cap > 0u ? scratch.alloc_array<u32>(solver_cap) : nullptr;
        f32* solver_accum_jt1 =
            solver_cap > 0u ? scratch.alloc_array<f32>(solver_cap) : nullptr;
        f32* solver_accum_jt2 =
            solver_cap > 0u ? scratch.alloc_array<f32>(solver_cap) : nullptr;
        if (!solver_contacts || !solver_out_idx || !solver_accum_jt1 || !solver_accum_jt2) {
            solver_contacts = nullptr;
            solver_out_idx = nullptr;
            solver_accum_jt1 = nullptr;
            solver_accum_jt2 = nullptr;
        }
        u32 solver_count = 0u;
        u32 out_count = 0u;

        // Broad-phase + deterministic narrow-phase pair detection (body_a < body_b guaranteed).
        for (u32 i = 0u; i < active_body_count; ++i) {
            const u32 body_a = active_ids[i];
            const AABB3& bounds_a = bounds[i];
            for (u32 j = i + 1u; j < active_body_count; ++j) {
                const u32 body_b = active_ids[j];
                const bool body_a_immovable = (is_static_[body_a] != 0u || is_kinematic_[body_a] != 0u);
                const bool body_b_immovable = (is_static_[body_b] != 0u || is_kinematic_[body_b] != 0u);
                if (body_a_immovable && body_b_immovable) {
                    continue;
                }
                const bool body_a_inactive = (body_a_immovable || sleeping_[body_a] != 0u);
                const bool body_b_inactive = (body_b_immovable || sleeping_[body_b] != 0u);
                if (body_a_inactive && body_b_inactive) {
                    continue;
                }
                if (((layer_mask_[body_a] & collide_mask_[body_b]) == 0u) ||
                    ((layer_mask_[body_b] & collide_mask_[body_a]) == 0u)) {
                    continue;
                }
                if (!bounds_a.overlaps(bounds[j])) {
                    continue;
                }

                Vec3 contact_normal{};
                Vec3 contact_point{};
                f32 penetration_depth = 0.0f;
                if (!collide_bodies(body_a, body_b, contact_normal, contact_point, penetration_depth)) {
                    continue;
                }

                // Wake a sleeping dynamic body if contacted by a moving awake body or kinematic platform.
                if (is_trigger_[body_a] == 0u && is_trigger_[body_b] == 0u) {
                    if (sleeping_[body_a] != 0u && is_static_[body_a] == 0u && is_kinematic_[body_a] == 0u &&
                        is_static_[body_b] == 0u && sleeping_[body_b] == 0u) {
                        const f32 lin_vel_b_sq =
                            vel_x_[body_b] * vel_x_[body_b] + vel_y_[body_b] * vel_y_[body_b] + vel_z_[body_b] * vel_z_[body_b];
                        const f32 ang_vel_b_sq =
                            ang_vel_x_[body_b] * ang_vel_x_[body_b] + ang_vel_y_[body_b] * ang_vel_y_[body_b] + ang_vel_z_[body_b] * ang_vel_z_[body_b];
                        if (lin_vel_b_sq > kSleepLinearVelSq || ang_vel_b_sq > kSleepAngularVelSq) {
                            sleeping_[body_a] = 0u;
                            sleep_timer_[body_a] = 0.0f;
                        }
                    } else if (sleeping_[body_b] != 0u && is_static_[body_b] == 0u && is_kinematic_[body_b] == 0u &&
                               is_static_[body_a] == 0u && sleeping_[body_a] == 0u) {
                        const f32 lin_vel_a_sq =
                            vel_x_[body_a] * vel_x_[body_a] + vel_y_[body_a] * vel_y_[body_a] + vel_z_[body_a] * vel_z_[body_a];
                        const f32 ang_vel_a_sq =
                            ang_vel_x_[body_a] * ang_vel_x_[body_a] + ang_vel_y_[body_a] * ang_vel_y_[body_a] + ang_vel_z_[body_a] * ang_vel_z_[body_a];
                        if (lin_vel_a_sq > kSleepLinearVelSq || ang_vel_a_sq > kSleepAngularVelSq) {
                            sleeping_[body_b] = 0u;
                            sleep_timer_[body_b] = 0.0f;
                        }
                    }
                }

                Contact3D contact{};
                contact.body_a = body_a;
                contact.body_b = body_b;
                contact.normal = contact_normal;
                contact.point = contact_point;
                contact.penetration = penetration_depth;
                contact.impulse = 0.0f;

                u32 recorded_idx = kInvalidBody;
                if (out_contacts != nullptr && out_count < max_contacts) {
                    recorded_idx = out_count;
                    out_contacts[out_count++] = contact;
                }

                // Trigger pairs emit contact notifications immediately (for overlap sensors)
                // but skip the impulse/positional solver so bodies pass through freely.
                // Solid pairs are queued and recorded into last_step_contacts_ only after
                // resolution so callers observe the final accumulated normal impulse.
                if (is_trigger_[body_a] != 0u || is_trigger_[body_b] != 0u) {
                    if (last_step_contact_count_ < kMaxLastStepContacts) {
                        last_step_contacts_[last_step_contact_count_++] = contact;
                    }
                    continue;
                }

                if (solver_contacts != nullptr && solver_out_idx != nullptr &&
                    solver_accum_jt1 != nullptr && solver_accum_jt2 != nullptr && solver_count < solver_cap) {
                    solver_contacts[solver_count] = contact;
                    solver_out_idx[solver_count] = recorded_idx;
                    solver_accum_jt1[solver_count] = 0.0f;
                    solver_accum_jt2[solver_count] = 0.0f;
                    ++solver_count;
                } else {
                    f32 accum_jt1 = 0.0f;
                    f32 accum_jt2 = 0.0f;
                    resolve_velocity_contact(contact, true, accum_jt1, accum_jt2);
                    resolve_position_contact(contact);
                    if (recorded_idx != kInvalidBody && out_contacts != nullptr) {
                        out_contacts[recorded_idx].impulse = contact.impulse;
                    }
                    if (last_step_contact_count_ < kMaxLastStepContacts) {
                        last_step_contacts_[last_step_contact_count_++] = contact;
                    }
                }
            }
        }

        // Iterative impulse + Coulomb friction solver (deterministic fixed iteration count).
        // Restitution is applied only on iteration 0 so resting contacts never bounce.
        constexpr u32 kSolverIterations = 4u;
        for (u32 iter = 0u; iter < kSolverIterations; ++iter) {
            const bool apply_restitution = (iter == 0u);
            for (u32 k = 0u; k < solver_count; ++k) {
                resolve_velocity_contact(solver_contacts[k], apply_restitution, solver_accum_jt1[k], solver_accum_jt2[k]);
            }
        }

        // Positional separation pass & write accumulated impulses back to caller output.
        for (u32 k = 0u; k < solver_count; ++k) {
            resolve_position_contact(solver_contacts[k]);
            const u32 out_idx = solver_out_idx[k];
            if (out_idx != kInvalidBody && out_contacts != nullptr) {
                out_contacts[out_idx].impulse = solver_contacts[k].impulse;
            }
            if (last_step_contact_count_ < kMaxLastStepContacts) {
                last_step_contacts_[last_step_contact_count_++] = solver_contacts[k];
            }
        }

        // Solve active distance and extended joints (velocity projection + positional correction).
        constexpr u32 kDistanceJointIterations = 4u;
        for (u32 iter = 0u; iter < kDistanceJointIterations; ++iter) {
            solve_joints_distance(dt);
            solve_joints_extended(dt);
        }

        // Resolve contacts against optional terrain heightmap for awake dynamic non-trigger bodies.
        if (terrain_heights_ != nullptr && terrain_grid_x_ >= 2u && terrain_grid_z_ >= 2u) {
            for (u32 i = 0u; i < active_body_count; ++i) {
                const u32 body_id = active_ids[i];
                if (is_static_[body_id] != 0u || is_kinematic_[body_id] != 0u ||
                    is_trigger_[body_id] != 0u || sleeping_[body_id] != 0u || inv_mass_[body_id] <= 0.0f) {
                    continue;
                }
                f32 terrain_y = 0.0f;
                f32 terrain_nx = 0.0f;
                f32 terrain_ny = 1.0f;
                f32 terrain_nz = 0.0f;
                if (!sample_terrain_height_and_normal(
                        pos_x_[body_id], pos_z_[body_id],
                        terrain_y, terrain_nx, terrain_ny, terrain_nz)) {
                    continue;
                }
                f32 clearance = hy_[body_id];
                const ShapeType body_shape_type = static_cast<ShapeType>(shape_[body_id]);
                if (body_shape_type == ShapeType::Sphere) {
                    clearance = radius_[body_id];
                } else if (body_shape_type == ShapeType::Capsule) {
                    const f32 half_seg = Capsule{{}, radius_[body_id], height_[body_id]}.half_segment();
                    clearance = radius_[body_id] + half_seg;
                }
                const f32 bottom_y = pos_y_[body_id] - clearance;
                if (bottom_y < terrain_y) {
                    const f32 pen = terrain_y - bottom_y;
                    const Vec3 terrain_normal{terrain_nx, terrain_ny, terrain_nz};
                    pos_x_[body_id] += terrain_normal.x * pen;
                    pos_y_[body_id] += terrain_normal.y * pen;
                    pos_z_[body_id] += terrain_normal.z * pen;

                    Vec3 body_vel{vel_x_[body_id], vel_y_[body_id], vel_z_[body_id]};
                    const f32 vel_along_n = body_vel.dot(terrain_normal);
                    f32 normal_impulse = 0.0f;
                    if (vel_along_n < 0.0f) {
                        const f32 e = (-vel_along_n >= 0.05f) ? restitution_[body_id] : 0.0f;
                        const f32 delta_vn = -(1.0f + e) * vel_along_n;
                        body_vel += terrain_normal * delta_vn;
                        normal_impulse = delta_vn / inv_mass_[body_id];

                        const Vec3 tangent_vel = body_vel - terrain_normal * body_vel.dot(terrain_normal);
                        const f32 tangent_speed = tangent_vel.length();
                        if (tangent_speed > 1e-6f) {
                            const f32 max_dv_t = delta_vn * friction_[body_id];
                            const f32 drop = (tangent_speed < max_dv_t) ? tangent_speed : max_dv_t;
                            body_vel -= tangent_vel * (drop / tangent_speed);
                        }

                        vel_x_[body_id] = body_vel.x;
                        vel_y_[body_id] = body_vel.y;
                        vel_z_[body_id] = body_vel.z;
                    }

                    if (last_step_contact_count_ < kMaxLastStepContacts) {
                        Contact3D terrain_contact{};
                        terrain_contact.body_a = body_id;
                        terrain_contact.body_b = 0xFFFFFFFEu;
                        terrain_contact.normal = terrain_normal;
                        terrain_contact.point = {pos_x_[body_id], terrain_y, pos_z_[body_id]};
                        terrain_contact.penetration = pen;
                        terrain_contact.impulse = normal_impulse;
                        last_step_contacts_[last_step_contact_count_++] = terrain_contact;
                    }
                }
            }
        }

        // Automatic deterministic sleeping for resting dynamic bodies.
        for (u32 i = 0u; i < active_body_count; ++i) {
            const u32 body_id = active_ids[i];
            if (is_static_[body_id] != 0u || is_kinematic_[body_id] != 0u ||
                inv_mass_[body_id] <= 0.0f || sleeping_[body_id] != 0u) {
                continue;
            }
            const f32 lin_vel_sq =
                vel_x_[body_id] * vel_x_[body_id] + vel_y_[body_id] * vel_y_[body_id] + vel_z_[body_id] * vel_z_[body_id];
            const f32 ang_vel_sq =
                ang_vel_x_[body_id] * ang_vel_x_[body_id] + ang_vel_y_[body_id] * ang_vel_y_[body_id] + ang_vel_z_[body_id] * ang_vel_z_[body_id];
            if (lin_vel_sq < kSleepLinearVelSq && ang_vel_sq < kSleepAngularVelSq) {
                sleep_timer_[body_id] += dt;
                if (sleep_timer_[body_id] >= kSleepTimeThreshold) {
                    sleeping_[body_id] = 1u;
                    vel_x_[body_id] = 0.0f;
                    vel_y_[body_id] = 0.0f;
                    vel_z_[body_id] = 0.0f;
                    ang_vel_x_[body_id] = 0.0f;
                    ang_vel_y_[body_id] = 0.0f;
                    ang_vel_z_[body_id] = 0.0f;
                }
            } else {
                sleep_timer_[body_id] = 0.0f;
            }
        }

        return out_count;
    }

    RaycastHit3D raycast(Vec3 origin,
                         Vec3 dir,
                         f32 max_dist,
                         u32 layer_mask = 0xFFFFFFFFu,
                         u32 ignore_body = kInvalidBody) const noexcept {
        RaycastHit3D best{};
        if (capacity_ == 0u ||
            !std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z) ||
            !std::isfinite(dir.x) || !std::isfinite(dir.y) || !std::isfinite(dir.z) ||
            !std::isfinite(max_dist) || max_dist < 0.0f) {
            return best;
        }
        const f32 dir_len_sq = dir.length_sq();
        if (!std::isfinite(dir_len_sq) || dir_len_sq <= 1e-12f) {
            return best;
        }
        const Vec3 d = dir * (1.0f / std::sqrt(dir_len_sq));
        f32 best_t = max_dist;

        for (u32 id = 0u; id < high_water_; ++id) {
            if (active_[id] == 0u || id == ignore_body) {
                continue;
            }
            if ((layer_mask_[id] & layer_mask) == 0u) {
                continue;
            }

            f32 t = 0.0f;
            Vec3 n{};
            bool hit = false;
            const Vec3 p{pos_x_[id], pos_y_[id], pos_z_[id]};
            switch (static_cast<ShapeType>(shape_[id])) {
                case ShapeType::Sphere:
                    hit = ray_vs_sphere(origin, d, best_t, Sphere{p, radius_[id]}, t, n);
                    break;
                case ShapeType::Capsule:
                    hit = ray_vs_capsule(origin, d, best_t, Capsule{p, radius_[id], height_[id]}, t, n);
                    break;
                case ShapeType::AABB:
                default:
                    if (is_rotated(id)) {
                        hit = ray_vs_obb(origin, d, best_t, make_obb(id), t, n);
                    } else {
                        hit = ray_vs_aabb(
                            origin, d, best_t, AABB3::from_center_extents(p, {hx_[id], hy_[id], hz_[id]}), t, n);
                    }
                    break;
            }

            if (hit && t >= 0.0f && t <= best_t && (!best.hit || t < best_t)) {
                best.hit = true;
                best.body = id;
                best.distance = t;
                best.normal = n;
                best.point = origin + d * t;
                best_t = t;
            }
        }

        return best;
    }

    u32 raycast_all(f32 ox, f32 oy, f32 oz,
                    f32 dx, f32 dy, f32 dz,
                    f32 max_dist,
                    u32 layer_mask,
                    RaycastHit3D* out_hits,
                    u32 max_hits) const noexcept {
        if (capacity_ == 0u || out_hits == nullptr || max_hits == 0u ||
            !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
            !std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) ||
            !std::isfinite(max_dist) || max_dist < 0.0f) {
            return 0u;
        }
        const Vec3 origin{ox, oy, oz};
        const Vec3 raw_dir{dx, dy, dz};
        const f32 dir_len_sq = raw_dir.length_sq();
        if (!std::isfinite(dir_len_sq) || dir_len_sq <= 1e-12f) {
            return 0u;
        }
        const Vec3 ray_dir = raw_dir * (1.0f / std::sqrt(dir_len_sq));

        u32 hit_count = 0u;
        for (u32 body_id = 0u; body_id < high_water_; ++body_id) {
            if (active_[body_id] == 0u || is_trigger_[body_id] != 0u) {
                continue;
            }
            if ((layer_mask_[body_id] & layer_mask) == 0u) {
                continue;
            }

            f32 ray_distance = 0.0f;
            Vec3 hit_normal{};
            bool hit = false;
            const Vec3 body_pos{pos_x_[body_id], pos_y_[body_id], pos_z_[body_id]};
            switch (static_cast<ShapeType>(shape_[body_id])) {
                case ShapeType::Sphere:
                    hit = ray_vs_sphere(origin, ray_dir, max_dist, Sphere{body_pos, radius_[body_id]}, ray_distance, hit_normal);
                    break;
                case ShapeType::Capsule:
                    hit = ray_vs_capsule(origin, ray_dir, max_dist, Capsule{body_pos, radius_[body_id], height_[body_id]}, ray_distance, hit_normal);
                    break;
                case ShapeType::AABB:
                default:
                    if (is_rotated(body_id)) {
                        hit = ray_vs_obb(origin, ray_dir, max_dist, make_obb(body_id), ray_distance, hit_normal);
                    } else {
                        hit = ray_vs_aabb(
                            origin,
                            ray_dir,
                            max_dist,
                            AABB3::from_center_extents(body_pos, {hx_[body_id], hy_[body_id], hz_[body_id]}),
                            ray_distance,
                            hit_normal);
                    }
                    break;
            }

            if (!hit || ray_distance < 0.0f || ray_distance > max_dist) {
                continue;
            }

            RaycastHit3D entry{};
            entry.body = body_id;
            entry.point = origin + ray_dir * ray_distance;
            entry.normal = hit_normal;
            entry.distance = ray_distance;
            entry.hit = true;

            // Deterministic insertion sort by ascending distance, tie-break by ascending body ID.
            auto is_before = [](const RaycastHit3D& lhs, const RaycastHit3D& rhs) noexcept -> bool {
                if (lhs.distance != rhs.distance) {
                    return lhs.distance < rhs.distance;
                }
                return lhs.body < rhs.body;
            };

            if (hit_count < max_hits) {
                u32 insert_idx = hit_count++;
                while (insert_idx > 0u && is_before(entry, out_hits[insert_idx - 1u])) {
                    out_hits[insert_idx] = out_hits[insert_idx - 1u];
                    --insert_idx;
                }
                out_hits[insert_idx] = entry;
            } else if (is_before(entry, out_hits[max_hits - 1u])) {
                u32 insert_idx = max_hits - 1u;
                while (insert_idx > 0u && is_before(entry, out_hits[insert_idx - 1u])) {
                    out_hits[insert_idx] = out_hits[insert_idx - 1u];
                    --insert_idx;
                }
                out_hits[insert_idx] = entry;
            }
        }

        return hit_count;
    }

    SphereCastHit3D sphere_cast(f32 ox, f32 oy, f32 oz,
                                f32 dx, f32 dy, f32 dz,
                                f32 radius,
                                f32 max_dist,
                                u32 layer_mask = 0xFFFFFFFFu) const noexcept {
        return sphere_cast_filtered(ox, oy, oz, dx, dy, dz, radius, max_dist, layer_mask, kInvalidBody, false);
    }

    MoveSlideResult move_and_slide(u32 body_id,
                                   Vec3 wish_vel,
                                   f32 dt,
                                   f32 max_slope_cos = 0.7f,
                                   f32 step_height = 0.35f) noexcept {
        MoveSlideResult res{};
        if (!is_active(body_id)) {
            return res;
        }
        Vec3 pos{pos_x_[body_id], pos_y_[body_id], pos_z_[body_id]};
        Vec3 vel = {
            std::isfinite(wish_vel.x) ? wish_vel.x : 0.0f,
            std::isfinite(wish_vel.y) ? wish_vel.y : 0.0f,
            std::isfinite(wish_vel.z) ? wish_vel.z : 0.0f,
        };
        if (!std::isfinite(dt) || dt <= 0.0f) {
            res.pos = pos;
            res.vel = vel;
            return res;
        }

        const bool started_grounded = probe_ground(body_id, pos, max_slope_cos, res.ground_normal);

        // Sub-step horizontal+vertical displacement so fast movers never tunnel thin walls.
        const Vec3 total_disp = vel * dt;
        const f32 disp_len = total_disp.length();
        const f32 min_extent = min_body_extent(body_id);
        u32 clamped_substeps = 1u;
        if (disp_len > min_extent * 0.5f && min_extent > 1e-4f) {
            const f32 raw_steps = std::ceil(disp_len / (min_extent * 0.5f));
            clamped_substeps =
                (!std::isfinite(raw_steps) || raw_steps >= 8.0f)
                    ? 8u
                    : (raw_steps < 1.0f ? 1u : static_cast<u32>(raw_steps));
        }
        const f32 sub_dt = dt / static_cast<f32>(clamped_substeps);

        bool grounded = false;
        Vec3 ground_normal{};

        for (u32 s = 0u; s < clamped_substeps; ++s) {
            Vec3 rem = vel * sub_dt;
            pos += rem;
            set_position(body_id, pos);

            constexpr u32 kResolveIters = 4u;
            for (u32 iter = 0u; iter < kResolveIters; ++iter) {
                bool any_hit = false;
                for (u32 other = 0u; other < high_water_; ++other) {
                    if (other == body_id || active_[other] == 0u || is_trigger_[other] != 0u) {
                        continue;
                    }
                    if (((layer_mask_[body_id] & collide_mask_[other]) == 0u) ||
                        ((layer_mask_[other] & collide_mask_[body_id]) == 0u)) {
                        continue;
                    }

                    Vec3 n{};
                    Vec3 pt{};
                    f32 pen = 0.0f;
                    if (!collide_bodies_directed(other, body_id, n, pt, pen)) {
                        continue;
                    }
                    // n points from `other` toward `body_id`.
                    any_hit = true;

                    // Optional stair step-up when hitting a steep wall-like obstacle while grounded (ignore ceilings).
                    if (step_height > 0.0f && n.y < max_slope_cos && n.y > -0.25f && (started_grounded || grounded)) {
                        const Vec3 saved_pos = pos;
                        const Vec3 lifted_pos{pos.x, pos.y + step_height, pos.z};
                        set_position(body_id, lifted_pos);
                        if (!overlaps_any_solid(body_id)) {
                            // Drop down onto the step surface.
                            Vec3 step_pos = lifted_pos;
                            constexpr u32 kDropSteps = 8u;
                            const f32 drop_inc = step_height / static_cast<f32>(kDropSteps);
                            bool landed = false;
                            Vec3 step_gn{};
                            for (u32 ds = 1u; ds <= kDropSteps; ++ds) {
                                const Vec3 probe_p{lifted_pos.x, lifted_pos.y - drop_inc * static_cast<f32>(ds), lifted_pos.z};
                                set_position(body_id, probe_p);
                                Vec3 hit_n{};
                                f32 hit_pen = 0.0f;
                                if (find_deepest_solid_overlap(body_id, hit_n, hit_pen)) {
                                    step_pos = probe_p + hit_n * (hit_pen + 1e-4f);
                                    if (hit_n.y >= max_slope_cos) {
                                        landed = true;
                                        step_gn = hit_n;
                                    }
                                    break;
                                }
                            }
                            if (landed) {
                                pos = step_pos;
                                set_position(body_id, pos);
                                grounded = true;
                                ground_normal = step_gn;
                                if (vel.y < 0.0f) {
                                    vel.y = 0.0f;
                                }
                                continue;
                            }
                        }
                        pos = saved_pos;
                        set_position(body_id, pos);
                    }

                    pos += n * (pen + 1e-4f);
                    set_position(body_id, pos);

                    if (n.y >= max_slope_cos) {
                        grounded = true;
                        ground_normal = n;
                    }

                    const f32 vn = vel.dot(n);
                    if (vn < 0.0f) {
                        vel -= n * vn;
                    }
                }
                if (!any_hit) {
                    break;
                }
            }
        }

        // Ground probe so flat walking along a floor still reports grounded == true.
        if (!grounded) {
            Vec3 probed_normal{};
            if (probe_ground(body_id, pos, max_slope_cos, probed_normal)) {
                grounded = true;
                ground_normal = probed_normal;
            }
        }

        set_position(body_id, pos);
        set_velocity(body_id, vel);

        res.pos = pos;
        res.vel = vel;
        res.ground_normal = ground_normal;
        res.grounded = grounded;
        return res;
    }

    u64 state_hash() const noexcept {
        u64 h = kFnv1aOffsetBasis64;
        h = fnv1a_64_value(h, capacity_);
        h = fnv1a_64_value(h, high_water_);
        h = fnv1a_64_value(h, active_count_);
        for (u32 id = 0u; id < high_water_; ++id) {
            h = fnv1a_64_value(h, active_[id]);
            if (active_[id] == 0u) {
                continue;
            }
            h = hash_f32(h, pos_x_[id]);
            h = hash_f32(h, pos_y_[id]);
            h = hash_f32(h, pos_z_[id]);
            h = hash_f32(h, vel_x_[id]);
            h = hash_f32(h, vel_y_[id]);
            h = hash_f32(h, vel_z_[id]);
            h = hash_f32(h, rot_x_[id]);
            h = hash_f32(h, rot_y_[id]);
            h = hash_f32(h, rot_z_[id]);
            h = hash_f32(h, rot_w_[id]);
            h = hash_f32(h, ang_vel_x_[id]);
            h = hash_f32(h, ang_vel_y_[id]);
            h = hash_f32(h, ang_vel_z_[id]);
            h = hash_f32(h, hx_[id]);
            h = hash_f32(h, hy_[id]);
            h = hash_f32(h, hz_[id]);
            h = hash_f32(h, radius_[id]);
            h = hash_f32(h, height_[id]);
            h = hash_f32(h, inv_mass_[id]);
            h = hash_f32(h, restitution_[id]);
            h = hash_f32(h, friction_[id]);
            h = fnv1a_64_value(h, layer_mask_[id]);
            h = fnv1a_64_value(h, collide_mask_[id]);
            h = fnv1a_64_value(h, shape_[id]);
            h = fnv1a_64_value(h, is_static_[id]);
            h = fnv1a_64_value(h, is_trigger_[id]);
            h = fnv1a_64_value(h, is_kinematic_[id]);
            h = fnv1a_64_value(h, enable_ccd_[id]);
            h = hash_f32(h, gravity_scale_[id]);
            h = fnv1a_64_value(h, sleeping_[id]);
            h = hash_f32(h, sleep_timer_[id]);
            h = fnv1a_64_value(h, generation_[id]);
        }
        h = fnv1a_64_value(h, next_joint_id_);
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            const Joint3D& j = joints_[i];
            h = fnv1a_64_value(h, j.active);
            if (j.active == 0u) {
                continue;
            }
            h = fnv1a_64_value(h, j.id);
            h = fnv1a_64_value(h, j.body_a);
            h = fnv1a_64_value(h, j.body_b);
            h = hash_f32(h, j.anchor_a[0]);
            h = hash_f32(h, j.anchor_a[1]);
            h = hash_f32(h, j.anchor_a[2]);
            h = hash_f32(h, j.anchor_b[0]);
            h = hash_f32(h, j.anchor_b[1]);
            h = hash_f32(h, j.anchor_b[2]);
            h = hash_f32(h, j.rest_length);
            h = hash_f32(h, j.stiffness);
            h = hash_f32(h, j.damping);
            h = fnv1a_64_value(h, j.kind);
            h = hash_f32(h, j.axis[0]);
            h = hash_f32(h, j.axis[1]);
            h = hash_f32(h, j.axis[2]);
            h = hash_f32(h, j.min_limit);
            h = hash_f32(h, j.max_limit);
            h = hash_f32(h, j.motor_speed);
            h = hash_f32(h, j.max_motor_force);
        }
        return h;
    }

private:
    struct OBB3DData {
        Vec3 center{};
        f32 half_extents[3] = {0.5f, 0.5f, 0.5f};
        Vec3 axes[3] = {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
        };
    };

    bool is_rotated(u32 id) const noexcept {
        return (std::fabs(rot_x_[id]) + std::fabs(rot_y_[id]) + std::fabs(rot_z_[id])) > 1e-4f;
    }

    OBB3DData make_obb(u32 id) const noexcept {
        OBB3DData obb{};
        obb.center = {pos_x_[id], pos_y_[id], pos_z_[id]};
        obb.half_extents[0] = hx_[id];
        obb.half_extents[1] = hy_[id];
        obb.half_extents[2] = hz_[id];
        const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
        obb.axes[0] = q.rotate_vec({1.0f, 0.0f, 0.0f}).normalized();
        obb.axes[1] = q.rotate_vec({0.0f, 1.0f, 0.0f}).normalized();
        obb.axes[2] = q.rotate_vec({0.0f, 0.0f, 1.0f}).normalized();
        return obb;
    }

    static constexpr f32 clamp_f32(f32 v, f32 lo, f32 hi) noexcept {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    static u64 hash_f32(u64 h, f32 v) noexcept {
        const f32 canon = (v == 0.0f) ? 0.0f : v;
        return fnv1a_64_value(h, canon);
    }

    f32 min_body_extent(u32 id) const noexcept {
        switch (static_cast<ShapeType>(shape_[id])) {
            case ShapeType::Sphere:
            case ShapeType::Capsule:
                return radius_[id];
            case ShapeType::AABB:
            default: {
                const f32 mxy = hx_[id] < hy_[id] ? hx_[id] : hy_[id];
                return mxy < hz_[id] ? mxy : hz_[id];
            }
        }
    }

    void wake_overlapping_sleepers(const AABB3& region, u32 skip_id) noexcept {
        constexpr f32 kWakePad = 0.15f;
        const AABB3 padded{
            {region.min.x - kWakePad, region.min.y - kWakePad, region.min.z - kWakePad},
            {region.max.x + kWakePad, region.max.y + kWakePad, region.max.z + kWakePad},
        };
        for (u32 other = 0u; other < high_water_; ++other) {
            if (other == skip_id || active_[other] == 0u ||
                is_static_[other] != 0u || sleeping_[other] == 0u) {
                continue;
            }
            if (padded.overlaps(body_aabb(other))) {
                sleeping_[other] = 0u;
                sleep_timer_[other] = 0.0f;
            }
        }
    }

    static void compute_tangent_basis(Vec3 n, Vec3& out_t1, Vec3& out_t2) noexcept {
        const Vec3 ref = (std::fabs(n.x) < 0.57735f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
        const Vec3 c = n.cross(ref);
        const f32 len_sq = c.length_sq();
        out_t1 = (len_sq > 1e-12f) ? (c * (1.0f / std::sqrt(len_sq))) : Vec3{1.0f, 0.0f, 0.0f};
        out_t2 = n.cross(out_t1);
    }

    bool probe_ground(u32 body_id, Vec3 pos, f32 max_slope_cos, Vec3& out_normal) noexcept {
        constexpr f32 kProbeDist = 0.02f;
        const Vec3 saved{pos_x_[body_id], pos_y_[body_id], pos_z_[body_id]};
        pos_x_[body_id] = pos.x;
        pos_y_[body_id] = pos.y - kProbeDist;
        pos_z_[body_id] = pos.z;
        bool found = false;
        f32 best_ny = -1.0f;
        for (u32 other = 0u; other < high_water_; ++other) {
            if (other == body_id || active_[other] == 0u || is_trigger_[other] != 0u) {
                continue;
            }
            if (((layer_mask_[body_id] & collide_mask_[other]) == 0u) ||
                ((layer_mask_[other] & collide_mask_[body_id]) == 0u)) {
                continue;
            }
            Vec3 n{};
            Vec3 pt{};
            f32 pen = 0.0f;
            if (collide_bodies_directed(other, body_id, n, pt, pen) && n.y >= max_slope_cos) {
                if (n.y > best_ny) {
                    best_ny = n.y;
                    out_normal = n;
                    found = true;
                }
            }
        }
        pos_x_[body_id] = saved.x;
        pos_y_[body_id] = saved.y;
        pos_z_[body_id] = saved.z;
        return found;
    }

    bool overlaps_any_solid(u32 body_id) const noexcept {
        for (u32 other = 0u; other < high_water_; ++other) {
            if (other == body_id || active_[other] == 0u || is_trigger_[other] != 0u) {
                continue;
            }
            if (((layer_mask_[body_id] & collide_mask_[other]) == 0u) ||
                ((layer_mask_[other] & collide_mask_[body_id]) == 0u)) {
                continue;
            }
            Vec3 n{};
            Vec3 pt{};
            f32 pen = 0.0f;
            if (collide_bodies_directed(other, body_id, n, pt, pen)) {
                return true;
            }
        }
        return false;
    }

    bool find_deepest_solid_overlap(u32 body_id, Vec3& out_n, f32& out_pen) const noexcept {
        bool hit = false;
        f32 max_pen = 0.0f;
        for (u32 other = 0u; other < high_water_; ++other) {
            if (other == body_id || active_[other] == 0u || is_trigger_[other] != 0u) {
                continue;
            }
            if (((layer_mask_[body_id] & collide_mask_[other]) == 0u) ||
                ((layer_mask_[other] & collide_mask_[body_id]) == 0u)) {
                continue;
            }
            Vec3 n{};
            Vec3 pt{};
            f32 pen = 0.0f;
            if (collide_bodies_directed(other, body_id, n, pt, pen) && pen > max_pen) {
                hit = true;
                max_pen = pen;
                out_n = n;
                out_pen = pen;
            }
        }
        return hit;
    }

    // Narrow-phase with normal directed from `a` toward `b` (does not require a < b).
    bool collide_bodies_directed(u32 a, u32 b, Vec3& out_normal, Vec3& out_point, f32& out_pen) const noexcept {
        if (a < b) {
            return collide_bodies(a, b, out_normal, out_point, out_pen);
        }
        if (!collide_bodies(b, a, out_normal, out_point, out_pen)) {
            return false;
        }
        out_normal = -out_normal;
        return true;
    }

    // Narrow-phase: normal points from `body_a` toward `body_b`.
    bool collide_bodies(u32 body_a, u32 body_b, Vec3& out_normal, Vec3& out_point, f32& out_pen) const noexcept {
        const ShapeType shape_a = static_cast<ShapeType>(shape_[body_a]);
        const ShapeType shape_b = static_cast<ShapeType>(shape_[body_b]);
        const Vec3 pos_a{pos_x_[body_a], pos_y_[body_a], pos_z_[body_a]};
        const Vec3 pos_b{pos_x_[body_b], pos_y_[body_b], pos_z_[body_b]};

        if (shape_a == ShapeType::AABB && shape_b == ShapeType::AABB) {
            if (is_rotated(body_a) || is_rotated(body_b)) {
                return collide_obb_obb(make_obb(body_a), make_obb(body_b), out_normal, out_point, out_pen);
            }
            return collide_aabb_aabb(
                AABB3::from_center_extents(pos_a, {hx_[body_a], hy_[body_a], hz_[body_a]}),
                AABB3::from_center_extents(pos_b, {hx_[body_b], hy_[body_b], hz_[body_b]}),
                out_normal, out_point, out_pen);
        }
        if (shape_a == ShapeType::Sphere && shape_b == ShapeType::Sphere) {
            return collide_sphere_sphere(
                Sphere{pos_a, radius_[body_a]}, Sphere{pos_b, radius_[body_b]},
                out_normal, out_point, out_pen);
        }
        if (shape_a == ShapeType::Sphere && shape_b == ShapeType::AABB) {
            if (is_rotated(body_b)) {
                return collide_sphere_obb(Sphere{pos_a, radius_[body_a]}, make_obb(body_b), out_normal, out_point, out_pen);
            }
            return collide_sphere_aabb(
                Sphere{pos_a, radius_[body_a]},
                AABB3::from_center_extents(pos_b, {hx_[body_b], hy_[body_b], hz_[body_b]}),
                out_normal, out_point, out_pen);
        }
        if (shape_a == ShapeType::AABB && shape_b == ShapeType::Sphere) {
            const bool hit = is_rotated(body_a)
                ? collide_sphere_obb(Sphere{pos_b, radius_[body_b]}, make_obb(body_a), out_normal, out_point, out_pen)
                : collide_sphere_aabb(
                      Sphere{pos_b, radius_[body_b]},
                      AABB3::from_center_extents(pos_a, {hx_[body_a], hy_[body_a], hz_[body_a]}),
                      out_normal, out_point, out_pen);
            if (!hit) {
                return false;
            }
            out_normal = -out_normal;
            return true;
        }
        if (shape_a == ShapeType::Capsule && shape_b == ShapeType::Sphere) {
            return collide_capsule_sphere(
                Capsule{pos_a, radius_[body_a], height_[body_a]}, Sphere{pos_b, radius_[body_b]},
                out_normal, out_point, out_pen);
        }
        if (shape_a == ShapeType::Sphere && shape_b == ShapeType::Capsule) {
            if (!collide_capsule_sphere(
                    Capsule{pos_b, radius_[body_b], height_[body_b]}, Sphere{pos_a, radius_[body_a]},
                    out_normal, out_point, out_pen)) {
                return false;
            }
            out_normal = -out_normal;
            return true;
        }
        if (shape_a == ShapeType::Capsule && shape_b == ShapeType::Capsule) {
            return collide_capsule_capsule(
                Capsule{pos_a, radius_[body_a], height_[body_a]}, Capsule{pos_b, radius_[body_b], height_[body_b]},
                out_normal, out_point, out_pen);
        }
        if (shape_a == ShapeType::Capsule && shape_b == ShapeType::AABB) {
            if (is_rotated(body_b)) {
                return collide_capsule_obb(
                    Capsule{pos_a, radius_[body_a], height_[body_a]},
                    pos_b, {hx_[body_b], hy_[body_b], hz_[body_b]},
                    {rot_x_[body_b], rot_y_[body_b], rot_z_[body_b], rot_w_[body_b]},
                    out_normal, out_point, out_pen);
            }
            return collide_capsule_aabb(
                Capsule{pos_a, radius_[body_a], height_[body_a]},
                AABB3::from_center_extents(pos_b, {hx_[body_b], hy_[body_b], hz_[body_b]}),
                out_normal, out_point, out_pen);
        }
        if (shape_a == ShapeType::AABB && shape_b == ShapeType::Capsule) {
            const bool hit = is_rotated(body_a)
                ? collide_capsule_obb(
                      Capsule{pos_b, radius_[body_b], height_[body_b]},
                      pos_a, {hx_[body_a], hy_[body_a], hz_[body_a]},
                      {rot_x_[body_a], rot_y_[body_a], rot_z_[body_a], rot_w_[body_a]},
                      out_normal, out_point, out_pen)
                : collide_capsule_aabb(
                      Capsule{pos_b, radius_[body_b], height_[body_b]},
                      AABB3::from_center_extents(pos_a, {hx_[body_a], hy_[body_a], hz_[body_a]}),
                      out_normal, out_point, out_pen);
            if (!hit) {
                return false;
            }
            out_normal = -out_normal;
            return true;
        }
        return false;
    }

    static bool collide_aabb_aabb(const AABB3& a,
                                  const AABB3& b,
                                  Vec3& out_normal,
                                  Vec3& out_point,
                                  f32& out_pen) noexcept {
        const Vec3 ca = a.center();
        const Vec3 cb = b.center();
        const Vec3 ha = a.half_extents();
        const Vec3 hb = b.half_extents();
        const Vec3 d = cb - ca;

        const f32 ox = (ha.x + hb.x) - std::fabs(d.x);
        if (ox <= 0.0f) {
            return false;
        }
        const f32 oy = (ha.y + hb.y) - std::fabs(d.y);
        if (oy <= 0.0f) {
            return false;
        }
        const f32 oz = (ha.z + hb.z) - std::fabs(d.z);
        if (oz <= 0.0f) {
            return false;
        }

        if (ox <= oy && ox <= oz) {
            out_pen = ox;
            out_normal = d.x < 0.0f ? Vec3{-1.0f, 0.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
        } else if (oy <= oz) {
            out_pen = oy;
            out_normal = d.y < 0.0f ? Vec3{0.0f, -1.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
        } else {
            out_pen = oz;
            out_normal = d.z < 0.0f ? Vec3{0.0f, 0.0f, -1.0f} : Vec3{0.0f, 0.0f, 1.0f};
        }

        const Vec3 overlap_min = Vec3::max(a.min, b.min);
        const Vec3 overlap_max = Vec3::min(a.max, b.max);
        out_point = (overlap_min + overlap_max) * 0.5f;
        return true;
    }

    // Full 15-axis Separating Axis Theorem (SAT) OBB-vs-OBB narrow-phase.
    // Two convex oriented boxes separate iff there exists a separating plane along one of:
    //   - the 3 face normals of box_a,
    //   - the 3 face normals of box_b, or
    //   - the 9 edge-edge cross products (box_a.axes[i] x box_b.axes[j]).
    // Normal points from `box_a` toward `box_b`.
    static bool collide_obb_obb(const OBB3DData& box_a,
                                const OBB3DData& box_b,
                                Vec3& out_normal,
                                Vec3& out_point,
                                f32& out_pen) noexcept {
        // Small epsilon added to |R[i][j]| prevents degenerate near-parallel edge cross
        // products from reporting spurious zero-width separations due to float rounding.
        constexpr f32 kSatEps = 1e-6f;
        const f32* extents_a = box_a.half_extents;
        const f32* extents_b = box_b.half_extents;

        f32 rot_b_in_a[3][3]{};
        f32 abs_rot_b_in_a[3][3]{};
        for (i32 i = 0; i < 3; ++i) {
            for (i32 j = 0; j < 3; ++j) {
                rot_b_in_a[i][j] = box_a.axes[i].dot(box_b.axes[j]);
                abs_rot_b_in_a[i][j] = std::fabs(rot_b_in_a[i][j]) + kSatEps;
            }
        }

        const Vec3 center_delta_world = box_b.center - box_a.center;
        const f32 center_delta_a[3] = {
            center_delta_world.dot(box_a.axes[0]),
            center_delta_world.dot(box_a.axes[1]),
            center_delta_world.dot(box_a.axes[2]),
        };

        f32 min_overlap = 1e30f;
        Vec3 best_axis{};
        i32 best_type = -1;   // 0 = box_a face, 1 = box_b face, 2 = edge-edge
        i32 best_idx_a = 0;
        i32 best_idx_b = 0;
        bool best_valid = false;

        auto test_axis = [&](Vec3 axis_world, f32 radius_a, f32 radius_b, f32 dist_signed,
                             i32 axis_type, i32 idx_a, i32 idx_b) noexcept -> bool {
            const f32 len_sq = axis_world.length_sq();
            if (len_sq <= 1e-10f) {
                return true;
            }
            const f32 overlap = (radius_a + radius_b) - std::fabs(dist_signed);
            if (overlap <= 0.0f) {
                return false;
            }
            const f32 inv_len = 1.0f / std::sqrt(len_sq);
            const f32 world_overlap = overlap * inv_len;
            if (!best_valid || world_overlap < min_overlap) {
                min_overlap = world_overlap;
                Vec3 candidate_normal = axis_world * inv_len;
                // Orient normal from box_a toward box_b (aligned with center_delta_world).
                if (candidate_normal.dot(center_delta_world) < 0.0f) {
                    candidate_normal = -candidate_normal;
                }
                best_axis = candidate_normal;
                best_type = axis_type;
                best_idx_a = idx_a;
                best_idx_b = idx_b;
                best_valid = true;
            }
            return true;
        };

        // 1. Face axes of box_a.
        for (i32 i = 0; i < 3; ++i) {
            const f32 radius_a = extents_a[i];
            const f32 radius_b = extents_b[0] * abs_rot_b_in_a[i][0] +
                                 extents_b[1] * abs_rot_b_in_a[i][1] +
                                 extents_b[2] * abs_rot_b_in_a[i][2];
            if (!test_axis(box_a.axes[i], radius_a, radius_b, center_delta_a[i], 0, i, -1)) {
                return false;
            }
        }

        // 2. Face axes of box_b.
        for (i32 j = 0; j < 3; ++j) {
            const f32 radius_a = extents_a[0] * abs_rot_b_in_a[0][j] +
                                 extents_a[1] * abs_rot_b_in_a[1][j] +
                                 extents_a[2] * abs_rot_b_in_a[2][j];
            const f32 radius_b = extents_b[j];
            const f32 dist_on_b = center_delta_a[0] * rot_b_in_a[0][j] +
                                  center_delta_a[1] * rot_b_in_a[1][j] +
                                  center_delta_a[2] * rot_b_in_a[2][j];
            if (!test_axis(box_b.axes[j], radius_a, radius_b, dist_on_b, 1, -1, j)) {
                return false;
            }
        }

        // 3. Edge-edge cross-product axes (box_a.axes[i] x box_b.axes[j]).
        for (i32 i = 0; i < 3; ++i) {
            const i32 i1 = (i + 1) % 3;
            const i32 i2 = (i + 2) % 3;
            for (i32 j = 0; j < 3; ++j) {
                const i32 j1 = (j + 1) % 3;
                const i32 j2 = (j + 2) % 3;
                const Vec3 cross_axis = box_a.axes[i].cross(box_b.axes[j]);
                if (cross_axis.length_sq() <= 1e-8f) {
                    continue;
                }
                const f32 radius_a = extents_a[i1] * abs_rot_b_in_a[i2][j] + extents_a[i2] * abs_rot_b_in_a[i1][j];
                const f32 radius_b = extents_b[j1] * abs_rot_b_in_a[i][j2] + extents_b[j2] * abs_rot_b_in_a[i][j1];
                const f32 dist_on_cross =
                    center_delta_a[i2] * rot_b_in_a[i1][j] - center_delta_a[i1] * rot_b_in_a[i2][j];
                if (!test_axis(cross_axis, radius_a, radius_b, dist_on_cross, 2, i, j)) {
                    return false;
                }
            }
        }

        if (!best_valid) {
            return false;
        }

        auto support_point = [](const OBB3DData& box, Vec3 dir) noexcept -> Vec3 {
            Vec3 point = box.center;
            for (i32 i = 0; i < 3; ++i) {
                const f32 sign = (dir.dot(box.axes[i]) >= 0.0f) ? 1.0f : -1.0f;
                point += box.axes[i] * (sign * box.half_extents[i]);
            }
            return point;
        };

        out_normal = best_axis;
        out_pen = min_overlap;

        if (best_type == 0 || best_type == 1) {
            // Face-face contact: Sutherland-Hodgman clip incident face against reference face side planes
            // so large floors/walls never yield extreme corner support points.
            const OBB3DData& ref = (best_type == 0) ? box_a : box_b;
            const OBB3DData& inc = (best_type == 0) ? box_b : box_a;
            const f32* ref_e = (best_type == 0) ? extents_a : extents_b;
            const f32* inc_e = (best_type == 0) ? extents_b : extents_a;
            const i32 ref_idx = (best_type == 0) ? best_idx_a : best_idx_b;
            // best_axis points from box_a toward box_b; ref_n must point outward from ref toward inc.
            const Vec3 ref_n = (best_type == 0) ? best_axis : -best_axis;

            const i32 u_idx = (ref_idx + 1) % 3;
            const i32 v_idx = (ref_idx + 2) % 3;
            const Vec3 ref_u = ref.axes[u_idx];
            const Vec3 ref_v = ref.axes[v_idx];
            const f32 ref_eu = ref_e[u_idx];
            const f32 ref_ev = ref_e[v_idx];
            const Vec3 ref_face_center = ref.center + ref_n * ref_e[ref_idx];

            i32 inc_idx = 0;
            f32 max_abs_dot = -1.0f;
            f32 inc_dot = 0.0f;
            for (i32 k = 0; k < 3; ++k) {
                const f32 d = ref_n.dot(inc.axes[k]);
                const f32 ad = std::fabs(d);
                if (ad > max_abs_dot) {
                    max_abs_dot = ad;
                    inc_idx = k;
                    inc_dot = d;
                }
            }
            const f32 inc_sign = (inc_dot > 0.0f) ? -1.0f : 1.0f;
            const Vec3 inc_center = inc.center + inc.axes[inc_idx] * (inc_sign * inc_e[inc_idx]);
            const i32 iu = (inc_idx + 1) % 3;
            const i32 iv = (inc_idx + 2) % 3;
            const Vec3 inc_u = inc.axes[iu] * inc_e[iu];
            const Vec3 inc_v = inc.axes[iv] * inc_e[iv];

            Vec3 poly[16]{
                inc_center - inc_u - inc_v,
                inc_center + inc_u - inc_v,
                inc_center + inc_u + inc_v,
                inc_center - inc_u + inc_v,
            };
            usize poly_count = 4u;

            auto clip_plane = [&](Vec3 plane_n, f32 limit) noexcept {
                if (poly_count == 0u) return;
                Vec3 out_poly[16]{};
                usize out_count = 0u;
                Vec3 prev = poly[poly_count - 1u];
                f32 prev_d = (prev - ref_face_center).dot(plane_n) - limit;
                for (usize i = 0u; i < poly_count; ++i) {
                    const Vec3 cur = poly[i];
                    const f32 cur_d = (cur - ref_face_center).dot(plane_n) - limit;
                    const bool prev_in = (prev_d <= 0.0f);
                    const bool cur_in = (cur_d <= 0.0f);
                    if (prev_in != cur_in) {
                        const f32 denom = prev_d - cur_d;
                        const f32 frac = (std::fabs(denom) > 1e-8f) ? (prev_d / denom) : 0.0f;
                        if (out_count < 16u) {
                            out_poly[out_count++] = prev + (cur - prev) * frac;
                        }
                    }
                    if (cur_in && out_count < 16u) {
                        out_poly[out_count++] = cur;
                    }
                    prev = cur;
                    prev_d = cur_d;
                }
                for (usize i = 0u; i < out_count; ++i) {
                    poly[i] = out_poly[i];
                }
                poly_count = out_count;
            };

            clip_plane(ref_u, ref_eu);
            clip_plane(-ref_u, ref_eu);
            clip_plane(ref_v, ref_ev);
            clip_plane(-ref_v, ref_ev);

            Vec3 sum_in{};
            u32 count_in = 0u;
            Vec3 sum_all{};
            for (usize i = 0u; i < poly_count; ++i) {
                sum_all += poly[i];
                if ((poly[i] - ref_face_center).dot(ref_n) <= 0.01f) {
                    sum_in += poly[i];
                    ++count_in;
                }
            }
            if (count_in > 0u) {
                out_point = sum_in * (1.0f / static_cast<f32>(count_in));
            } else if (poly_count > 0u) {
                out_point = sum_all * (1.0f / static_cast<f32>(poly_count));
            } else {
                const Vec3 support_a = support_point(box_a, best_axis);
                const Vec3 support_b = support_point(box_b, -best_axis);
                out_point = (support_a + support_b) * 0.5f;
            }
        } else {
            // Edge-edge contact: closest midpoint between the two supporting edge segments.
            Vec3 ca = box_a.center;
            Vec3 cb = box_b.center;
            for (i32 k = 0; k < 3; ++k) {
                if (k != best_idx_a) {
                    const f32 s = (best_axis.dot(box_a.axes[k]) >= 0.0f) ? 1.0f : -1.0f;
                    ca += box_a.axes[k] * (s * extents_a[k]);
                }
                if (k != best_idx_b) {
                    const f32 s = ((-best_axis).dot(box_b.axes[k]) >= 0.0f) ? 1.0f : -1.0f;
                    cb += box_b.axes[k] * (s * extents_b[k]);
                }
            }
            const Vec3 da = box_a.axes[best_idx_a] * extents_a[best_idx_a];
            const Vec3 db = box_b.axes[best_idx_b] * extents_b[best_idx_b];
            const Vec3 p1 = ca - da;
            const Vec3 q1 = ca + da;
            const Vec3 p2 = cb - db;
            const Vec3 q2 = cb + db;

            const Vec3 d1 = q1 - p1;
            const Vec3 d2 = q2 - p2;
            const Vec3 rv = p1 - p2;
            const f32 aa = d1.dot(d1);
            const f32 ee = d2.dot(d2);
            const f32 ff = d2.dot(rv);
            f32 sc = 0.0f, tc = 0.0f;
            auto clamp01 = [](f32 x) noexcept { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); };
            if (aa <= 1e-8f && ee <= 1e-8f) {
                sc = 0.0f; tc = 0.0f;
            } else if (aa <= 1e-8f) {
                sc = 0.0f; tc = clamp01(ff / ee);
            } else {
                const f32 c = d1.dot(rv);
                if (ee <= 1e-8f) {
                    tc = 0.0f; sc = clamp01(-c / aa);
                } else {
                    const f32 bb = d1.dot(d2);
                    const f32 denom = aa * ee - bb * bb;
                    sc = (denom > 1e-8f) ? clamp01((bb * ff - c * ee) / denom) : 0.0f;
                    tc = (bb * sc + ff) / ee;
                    if (tc < 0.0f) {
                        tc = 0.0f;
                        sc = clamp01(-c / aa);
                    } else if (tc > 1.0f) {
                        tc = 1.0f;
                        sc = clamp01((bb - c) / aa);
                    }
                }
            }
            const Vec3 closest_a = p1 + d1 * sc;
            const Vec3 closest_b = p2 + d2 * tc;
            out_point = (closest_a + closest_b) * 0.5f;
        }
        return true;
    }

    // Normal points from `sphere` toward `obb`.
    static bool collide_sphere_obb(const Sphere& sphere,
                                   const OBB3DData& obb,
                                   Vec3& out_normal,
                                   Vec3& out_point,
                                   f32& out_pen) noexcept {
        const Vec3 rel_center = sphere.center - obb.center;
        Vec3 closest_point = obb.center;
        f32 local_coords[3]{};
        bool center_inside = true;

        for (i32 i = 0; i < 3; ++i) {
            const f32 proj_dist = rel_center.dot(obb.axes[i]);
            local_coords[i] = proj_dist;
            if (proj_dist > obb.half_extents[i]) {
                closest_point += obb.axes[i] * obb.half_extents[i];
                center_inside = false;
            } else if (proj_dist < -obb.half_extents[i]) {
                closest_point -= obb.axes[i] * obb.half_extents[i];
                center_inside = false;
            } else {
                closest_point += obb.axes[i] * proj_dist;
            }
        }

        if (!center_inside) {
            const Vec3 to_closest = closest_point - sphere.center;
            const f32 dist_sq = to_closest.length_sq();
            if (dist_sq >= sphere.radius * sphere.radius) {
                return false;
            }
            const f32 dist = std::sqrt(dist_sq);
            out_normal = (dist > 1e-6f) ? (to_closest * (1.0f / dist)) : -obb.axes[1];
            out_pen = sphere.radius - dist;
            out_point = closest_point;
            return true;
        }

        // Sphere center is inside OBB: normal points from sphere toward box (opposite of exit face).
        f32 min_face_dist = 1e30f;
        i32 best_axis = 0;
        f32 best_sign = 1.0f;
        for (i32 i = 0; i < 3; ++i) {
            const f32 dist_to_pos_face = obb.half_extents[i] - local_coords[i];
            if (dist_to_pos_face < min_face_dist) {
                min_face_dist = dist_to_pos_face;
                best_axis = i;
                best_sign = -1.0f;
            }
            const f32 dist_to_neg_face = obb.half_extents[i] + local_coords[i];
            if (dist_to_neg_face < min_face_dist) {
                min_face_dist = dist_to_neg_face;
                best_axis = i;
                best_sign = 1.0f;
            }
        }

        out_normal = obb.axes[best_axis] * best_sign;
        out_pen = sphere.radius + min_face_dist;
        out_point = sphere.center;
        return true;
    }

    static bool collide_sphere_sphere(const Sphere& a,
                                      const Sphere& b,
                                      Vec3& out_normal,
                                      Vec3& out_point,
                                      f32& out_pen) noexcept {
        const Vec3 d = b.center - a.center;
        const f32 r_sum = a.radius + b.radius;
        const f32 dist_sq = d.length_sq();
        if (dist_sq >= r_sum * r_sum) {
            return false;
        }
        if (dist_sq <= 1e-12f) {
            out_normal = {0.0f, 1.0f, 0.0f};
            out_pen = r_sum;
            out_point = a.center;
            return true;
        }
        const f32 dist = std::sqrt(dist_sq);
        out_normal = d * (1.0f / dist);
        out_pen = r_sum - dist;
        out_point = a.center + out_normal * (a.radius - out_pen * 0.5f);
        return true;
    }

    // Normal points from sphere `s` toward AABB `box`.
    static bool collide_sphere_aabb(const Sphere& s,
                                    const AABB3& box,
                                    Vec3& out_normal,
                                    Vec3& out_point,
                                    f32& out_pen) noexcept {
        const Vec3 closest{
            clamp_f32(s.center.x, box.min.x, box.max.x),
            clamp_f32(s.center.y, box.min.y, box.max.y),
            clamp_f32(s.center.z, box.min.z, box.max.z),
        };
        const Vec3 d = closest - s.center;
        const f32 dist_sq = d.length_sq();
        if (dist_sq >= s.radius * s.radius) {
            return false;
        }
        if (dist_sq > 1e-12f) {
            const f32 dist = std::sqrt(dist_sq);
            out_normal = d * (1.0f / dist);
            out_pen = s.radius - dist;
            out_point = closest;
            return true;
        }

        // Sphere center is inside the AABB: choose nearest face exit direction.
        const f32 dx_min = s.center.x - box.min.x;
        const f32 dx_max = box.max.x - s.center.x;
        const f32 dy_min = s.center.y - box.min.y;
        const f32 dy_max = box.max.y - s.center.y;
        const f32 dz_min = s.center.z - box.min.z;
        const f32 dz_max = box.max.z - s.center.z;

        f32 min_d = dx_min;
        // Normal points from sphere toward box (opposite of pushing sphere out of box).
        Vec3 n{1.0f, 0.0f, 0.0f};
        if (dx_max < min_d) {
            min_d = dx_max;
            n = {-1.0f, 0.0f, 0.0f};
        }
        if (dy_min < min_d) {
            min_d = dy_min;
            n = {0.0f, 1.0f, 0.0f};
        }
        if (dy_max < min_d) {
            min_d = dy_max;
            n = {0.0f, -1.0f, 0.0f};
        }
        if (dz_min < min_d) {
            min_d = dz_min;
            n = {0.0f, 0.0f, 1.0f};
        }
        if (dz_max < min_d) {
            min_d = dz_max;
            n = {0.0f, 0.0f, -1.0f};
        }

        out_normal = n;
        out_pen = s.radius + min_d;
        out_point = s.center;
        return true;
    }

    static bool collide_capsule_sphere(const Capsule& cap,
                                       const Sphere& sph,
                                       Vec3& out_normal,
                                       Vec3& out_point,
                                       f32& out_pen) noexcept {
        const f32 hs = cap.half_segment();
        const f32 cy = clamp_f32(sph.center.y, cap.center.y - hs, cap.center.y + hs);
        const Sphere cap_sph{{cap.center.x, cy, cap.center.z}, cap.radius};
        return collide_sphere_sphere(cap_sph, sph, out_normal, out_point, out_pen);
    }

    static bool collide_capsule_capsule(const Capsule& a,
                                        const Capsule& b,
                                        Vec3& out_normal,
                                        Vec3& out_point,
                                        f32& out_pen) noexcept {
        const f32 a_lo = a.center.y - a.half_segment();
        const f32 a_hi = a.center.y + a.half_segment();
        const f32 b_lo = b.center.y - b.half_segment();
        const f32 b_hi = b.center.y + b.half_segment();

        f32 ya = a.center.y;
        f32 yb = b.center.y;
        if (a_hi < b_lo) {
            ya = a_hi;
            yb = b_lo;
        } else if (b_hi < a_lo) {
            ya = a_lo;
            yb = b_hi;
        } else {
            const f32 ov_lo = a_lo > b_lo ? a_lo : b_lo;
            const f32 ov_hi = a_hi < b_hi ? a_hi : b_hi;
            const f32 mid = (ov_lo + ov_hi) * 0.5f;
            ya = mid;
            yb = mid;
        }
        return collide_sphere_sphere(
            Sphere{{a.center.x, ya, a.center.z}, a.radius},
            Sphere{{b.center.x, yb, b.center.z}, b.radius},
            out_normal, out_point, out_pen);
    }

    static bool collide_capsule_aabb(const Capsule& cap,
                                     const AABB3& box,
                                     Vec3& out_normal,
                                     Vec3& out_point,
                                     f32& out_pen) noexcept {
        const f32 seg_lo = cap.center.y - cap.half_segment();
        const f32 seg_hi = cap.center.y + cap.half_segment();
        f32 y_closest = cap.center.y;
        if (seg_hi < box.min.y) {
            y_closest = seg_hi;
        } else if (seg_lo > box.max.y) {
            y_closest = seg_lo;
        } else if (seg_lo <= box.min.y && seg_hi >= box.max.y) {
            const bool inside_xz =
                cap.center.x >= box.min.x && cap.center.x <= box.max.x &&
                cap.center.z >= box.min.z && cap.center.z <= box.max.z;
            if (inside_xz) {
                // Segment spans entire box Y and center lies inside box XZ footprint:
                // choose minimum penetration exit among all 6 faces (normal points cap -> box).
                const f32 pen_px = cap.radius + (box.max.x - cap.center.x);
                const f32 pen_nx = cap.radius + (cap.center.x - box.min.x);
                const f32 pen_py = cap.radius + (box.max.y - seg_lo);
                const f32 pen_ny = cap.radius + (seg_hi - box.min.y);
                const f32 pen_pz = cap.radius + (box.max.z - cap.center.z);
                const f32 pen_nz = cap.radius + (cap.center.z - box.min.z);

                f32 min_pen = pen_px;
                Vec3 n{-1.0f, 0.0f, 0.0f};
                if (pen_nx < min_pen) { min_pen = pen_nx; n = {1.0f, 0.0f, 0.0f}; }
                if (pen_py < min_pen) { min_pen = pen_py; n = {0.0f, -1.0f, 0.0f}; }
                if (pen_ny < min_pen) { min_pen = pen_ny; n = {0.0f, 1.0f, 0.0f}; }
                if (pen_pz < min_pen) { min_pen = pen_pz; n = {0.0f, 0.0f, -1.0f}; }
                if (pen_nz < min_pen) { min_pen = pen_nz; n = {0.0f, 0.0f, 1.0f}; }

                out_normal = n;
                out_pen = min_pen;
                out_point = {
                    clamp_f32(cap.center.x, box.min.x, box.max.x),
                    clamp_f32(cap.center.y, box.min.y, box.max.y),
                    clamp_f32(cap.center.z, box.min.z, box.max.z),
                };
                return true;
            }
            // Outside box XZ: any Y in [box.min.y, box.max.y] gives the exact horizontal closest point.
            y_closest = (box.min.y + box.max.y) * 0.5f;
        } else {
            const f32 ov_lo = seg_lo > box.min.y ? seg_lo : box.min.y;
            const f32 ov_hi = seg_hi < box.max.y ? seg_hi : box.max.y;
            y_closest = (ov_lo + ov_hi) * 0.5f;
        }
        return collide_sphere_aabb(
            Sphere{{cap.center.x, y_closest, cap.center.z}, cap.radius},
            box, out_normal, out_point, out_pen);
    }

    SphereCastHit3D sphere_cast_filtered(f32 ox, f32 oy, f32 oz,
                                         f32 dx, f32 dy, f32 dz,
                                         f32 radius,
                                         f32 max_dist,
                                         u32 layer_mask,
                                         u32 ignore_body,
                                         bool only_static_or_kinematic) const noexcept {
        SphereCastHit3D best{};
        if (capacity_ == 0u ||
            !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
            !std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) ||
            !std::isfinite(radius) || radius < 0.0f ||
            !std::isfinite(max_dist) || max_dist < 0.0f) {
            return best;
        }
        const Vec3 origin{ox, oy, oz};
        const Vec3 raw_dir{dx, dy, dz};
        const f32 dir_len_sq = raw_dir.length_sq();
        if (!std::isfinite(dir_len_sq) || dir_len_sq <= 1e-12f) {
            return best;
        }
        const Vec3 ray_dir = raw_dir * (1.0f / std::sqrt(dir_len_sq));
        f32 best_distance = max_dist;

        for (u32 body_id = 0u; body_id < high_water_; ++body_id) {
            if (active_[body_id] == 0u || is_trigger_[body_id] != 0u || body_id == ignore_body) {
                continue;
            }
            if (only_static_or_kinematic && is_static_[body_id] == 0u && is_kinematic_[body_id] == 0u) {
                continue;
            }
            if ((layer_mask_[body_id] & layer_mask) == 0u) {
                continue;
            }

            f32 ray_distance = 0.0f;
            Vec3 hit_normal{};
            Vec3 impact_pt{};
            bool hit = false;
            const Vec3 body_pos{pos_x_[body_id], pos_y_[body_id], pos_z_[body_id]};
            switch (static_cast<ShapeType>(shape_[body_id])) {
                case ShapeType::Sphere: {
                    const Sphere expanded{body_pos, radius_[body_id] + radius};
                    if (ray_vs_sphere(origin, ray_dir, best_distance, expanded, ray_distance, hit_normal)) {
                        hit = true;
                        impact_pt = body_pos + hit_normal * radius_[body_id];
                    }
                    break;
                }
                case ShapeType::Capsule: {
                    const AABB3 bounds = Capsule{body_pos, radius_[body_id], height_[body_id]}.bounds();
                    const AABB3 expanded{
                        {bounds.min.x - radius, bounds.min.y - radius, bounds.min.z - radius},
                        {bounds.max.x + radius, bounds.max.y + radius, bounds.max.z + radius},
                    };
                    if (ray_vs_aabb(origin, ray_dir, best_distance, expanded, ray_distance, hit_normal)) {
                        hit = true;
                        const Vec3 sweep_pos = origin + ray_dir * ray_distance;
                        impact_pt = {
                            clamp_f32(sweep_pos.x, bounds.min.x, bounds.max.x),
                            clamp_f32(sweep_pos.y, bounds.min.y, bounds.max.y),
                            clamp_f32(sweep_pos.z, bounds.min.z, bounds.max.z),
                        };
                    }
                    break;
                }
                case ShapeType::AABB:
                default: {
                    if (is_rotated(body_id)) {
                        const OBB3DData obb = make_obb(body_id);
                        OBB3DData expanded = obb;
                        expanded.half_extents[0] += radius;
                        expanded.half_extents[1] += radius;
                        expanded.half_extents[2] += radius;
                        if (ray_vs_obb(origin, ray_dir, best_distance, expanded, ray_distance, hit_normal)) {
                            hit = true;
                            const Vec3 sweep_pos = origin + ray_dir * ray_distance;
                            const Vec3 rel_offset = sweep_pos - obb.center;
                            impact_pt = obb.center;
                            for (u32 axis_idx = 0u; axis_idx < 3u; ++axis_idx) {
                                const f32 proj = clamp_f32(
                                    rel_offset.dot(obb.axes[axis_idx]),
                                    -obb.half_extents[axis_idx],
                                    obb.half_extents[axis_idx]);
                                impact_pt += obb.axes[axis_idx] * proj;
                            }
                        }
                    } else {
                        const AABB3 bounds = AABB3::from_center_extents(body_pos, {hx_[body_id], hy_[body_id], hz_[body_id]});
                        const AABB3 expanded{
                            {bounds.min.x - radius, bounds.min.y - radius, bounds.min.z - radius},
                            {bounds.max.x + radius, bounds.max.y + radius, bounds.max.z + radius},
                        };
                        if (ray_vs_aabb(origin, ray_dir, best_distance, expanded, ray_distance, hit_normal)) {
                            hit = true;
                            const Vec3 sweep_pos = origin + ray_dir * ray_distance;
                            impact_pt = {
                                clamp_f32(sweep_pos.x, bounds.min.x, bounds.max.x),
                                clamp_f32(sweep_pos.y, bounds.min.y, bounds.max.y),
                                clamp_f32(sweep_pos.z, bounds.min.z, bounds.max.z),
                            };
                        }
                    }
                    break;
                }
            }

            if (hit && ray_distance >= 0.0f && ray_distance <= best_distance &&
                (!best.hit || ray_distance < best_distance)) {
                best.hit = true;
                best.body_id = body_id;
                best.distance = ray_distance;
                best.hx = impact_pt.x;
                best.hy = impact_pt.y;
                best.hz = impact_pt.z;
                best.nx = hit_normal.x;
                best.ny = hit_normal.y;
                best.nz = hit_normal.z;
                best_distance = ray_distance;
            }
        }

        return best;
    }

    bool sample_terrain_height_and_normal(f32 world_x, f32 world_z,
                                          f32& out_y,
                                          f32& out_nx, f32& out_ny, f32& out_nz) const noexcept {
        if (terrain_heights_ == nullptr || terrain_grid_x_ < 2u || terrain_grid_z_ < 2u ||
            !std::isfinite(world_x) || !std::isfinite(world_z)) {
            return false;
        }
        const f32 world_w = static_cast<f32>(terrain_grid_x_ - 1u) * terrain_cell_size_;
        const f32 world_d = static_cast<f32>(terrain_grid_z_ - 1u) * terrain_cell_size_;
        if (world_x < 0.0f || world_x > world_w || world_z < 0.0f || world_z > world_d) {
            return false;
        }
        const f32 fx = world_x / terrain_cell_size_;
        const f32 fz = world_z / terrain_cell_size_;
        const u32 gx = static_cast<u32>(fx) < (terrain_grid_x_ - 1u) ? static_cast<u32>(fx) : (terrain_grid_x_ - 2u);
        const u32 gz = static_cast<u32>(fz) < (terrain_grid_z_ - 1u) ? static_cast<u32>(fz) : (terrain_grid_z_ - 2u);
        const f32 tx = clamp_f32(fx - static_cast<f32>(gx), 0.0f, 1.0f);
        const f32 tz = clamp_f32(fz - static_cast<f32>(gz), 0.0f, 1.0f);

        const f32 h00 = terrain_heights_[gz * terrain_grid_x_ + gx];
        const f32 h10 = terrain_heights_[gz * terrain_grid_x_ + (gx + 1u)];
        const f32 h01 = terrain_heights_[(gz + 1u) * terrain_grid_x_ + gx];
        const f32 h11 = terrain_heights_[(gz + 1u) * terrain_grid_x_ + (gx + 1u)];

        const f32 hx0 = h00 + (h10 - h00) * tx;
        const f32 hx1 = h01 + (h11 - h01) * tx;
        out_y = hx0 + (hx1 - hx0) * tz;

        const f32 dh_dx = ((h10 - h00) * (1.0f - tz) + (h11 - h01) * tz) / terrain_cell_size_;
        const f32 dh_dz = ((h01 - h00) * (1.0f - tx) + (h11 - h10) * tx) / terrain_cell_size_;
        const Vec3 normal = Vec3{-dh_dx, 1.0f, -dh_dz}.normalized();
        out_nx = normal.x;
        out_ny = normal.y;
        out_nz = normal.z;
        return true;
    }

    Vec3 inv_inertia_mul(u32 id, Vec3 v) const noexcept {
        if (is_static_[id] != 0u || is_kinematic_[id] != 0u || inv_mass_[id] <= 0.0f) {
            return {};
        }
        const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
        const Vec3 local = q.conjugate().rotate_vec(v);
        const Vec3 scaled{
            local.x * inv_inertia_x_[id],
            local.y * inv_inertia_y_[id],
            local.z * inv_inertia_z_[id],
        };
        return q.rotate_vec(scaled);
    }

    static bool collide_capsule_obb(const Capsule& cap,
                                    const Vec3& box_pos,
                                    const Vec3& box_half,
                                    const Quat& box_rot,
                                    Vec3& out_normal,
                                    Vec3& out_point,
                                    f32& out_pen) noexcept {
        const Quat q = box_rot.normalized();
        const Quat q_inv = q.conjugate();
        const f32 hs = cap.half_segment();
        const Vec3 a_loc = q_inv.rotate_vec(Vec3{cap.center.x, cap.center.y - hs, cap.center.z} - box_pos);
        const Vec3 b_loc = q_inv.rotate_vec(Vec3{cap.center.x, cap.center.y + hs, cap.center.z} - box_pos);
        const Vec3 seg = b_loc - a_loc;
        const f32 seg_len_sq = seg.length_sq();
        const AABB3 local_box = AABB3::from_center_extents({0.0f, 0.0f, 0.0f}, box_half);

        auto closest_on_box = [&](Vec3 pt) noexcept -> Vec3 {
            return {
                clamp_f32(pt.x, local_box.min.x, local_box.max.x),
                clamp_f32(pt.y, local_box.min.y, local_box.max.y),
                clamp_f32(pt.z, local_box.min.z, local_box.max.z),
            };
        };
        auto seg_dist_sq = [&](Vec3 pt) noexcept -> f32 {
            const Vec3 d = pt - closest_on_box(pt);
            return d.length_sq();
        };

        Vec3 best_pt = (a_loc + b_loc) * 0.5f;
        if (seg_len_sq > 1e-12f) {
            for (u32 iter = 0u; iter < 4u; ++iter) {
                const Vec3 bc = closest_on_box(best_pt);
                const f32 t = clamp_f32((bc - a_loc).dot(seg) / seg_len_sq, 0.0f, 1.0f);
                best_pt = a_loc + seg * t;
            }
            const f32 d_best = seg_dist_sq(best_pt);
            const f32 d_a = seg_dist_sq(a_loc);
            const f32 d_b = seg_dist_sq(b_loc);
            if (d_a < d_best && d_a <= d_b) {
                best_pt = a_loc;
            } else if (d_b < d_best) {
                best_pt = b_loc;
            }
        }

        Vec3 local_n{};
        Vec3 local_pt{};
        if (!collide_sphere_aabb(Sphere{best_pt, cap.radius}, local_box, local_n, local_pt, out_pen)) {
            return false;
        }
        out_normal = q.rotate_vec(local_n);
        out_point = box_pos + q.rotate_vec(local_pt);
        return true;
    }

    void resolve_velocity_contact(Contact3D& c, bool apply_restitution, f32& accum_jt1, f32& accum_jt2) noexcept {
        const u32 a = c.body_a;
        const u32 b = c.body_b;
        const f32 ima = (sleeping_[a] != 0u || is_kinematic_[a] != 0u) ? 0.0f : inv_mass_[a];
        const f32 imb = (sleeping_[b] != 0u || is_kinematic_[b] != 0u) ? 0.0f : inv_mass_[b];
        const f32 im_sum = ima + imb;
        if (im_sum <= 0.0f) {
            return;
        }

        const Vec3 ra{
            c.point.x - pos_x_[a],
            c.point.y - pos_y_[a],
            c.point.z - pos_z_[a],
        };
        const Vec3 rb{
            c.point.x - pos_x_[b],
            c.point.y - pos_y_[b],
            c.point.z - pos_z_[b],
        };
        const Vec3 wa{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
        const Vec3 wb{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
        const Vec3 va_pt = Vec3{vel_x_[a], vel_y_[a], vel_z_[a]} + wa.cross(ra);
        const Vec3 vb_pt = Vec3{vel_x_[b], vel_y_[b], vel_z_[b]} + wb.cross(rb);
        const Vec3 rv = vb_pt - va_pt;
        const f32 vel_along_n = rv.dot(c.normal);
        if (vel_along_n < 0.0f) {
            const Vec3 ang_term_a = (sleeping_[a] != 0u) ? Vec3{} : inv_inertia_mul(a, ra.cross(c.normal)).cross(ra);
            const Vec3 ang_term_b = (sleeping_[b] != 0u) ? Vec3{} : inv_inertia_mul(b, rb.cross(c.normal)).cross(rb);
            const f32 denom = im_sum + c.normal.dot(ang_term_a + ang_term_b);
            if (denom > 1e-12f) {
                const f32 raw_e = restitution_[a] > restitution_[b] ? restitution_[a] : restitution_[b];
                const f32 e = (apply_restitution && -vel_along_n >= 0.05f) ? raw_e : 0.0f;
                const f32 dj = -(1.0f + e) * vel_along_n / denom;
                const f32 prev_j = c.impulse;
                const f32 new_j = (prev_j + dj > 0.0f) ? (prev_j + dj) : 0.0f;
                const f32 applied_j = new_j - prev_j;
                c.impulse = new_j;

                const Vec3 imp_n = c.normal * applied_j;
                vel_x_[a] -= imp_n.x * ima;
                vel_y_[a] -= imp_n.y * ima;
                vel_z_[a] -= imp_n.z * ima;
                vel_x_[b] += imp_n.x * imb;
                vel_y_[b] += imp_n.y * imb;
                vel_z_[b] += imp_n.z * imb;

                if (sleeping_[a] == 0u) {
                    const Vec3 dwa = inv_inertia_mul(a, ra.cross(imp_n));
                    ang_vel_x_[a] -= dwa.x;
                    ang_vel_y_[a] -= dwa.y;
                    ang_vel_z_[a] -= dwa.z;
                }
                if (sleeping_[b] == 0u) {
                    const Vec3 dwb = inv_inertia_mul(b, rb.cross(imp_n));
                    ang_vel_x_[b] += dwb.x;
                    ang_vel_y_[b] += dwb.y;
                    ang_vel_z_[b] += dwb.z;
                }
            }
        }

        if (c.impulse <= 0.0f) {
            return;
        }

        const f32 mu = std::sqrt(friction_[a] * friction_[b]);
        if (mu <= 0.0f) {
            return;
        }

        // 2-axis orthonormal Coulomb friction cone clamped to total accumulated normal impulse.
        const Vec3 wa2{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
        const Vec3 wb2{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
        const Vec3 va_after = Vec3{vel_x_[a], vel_y_[a], vel_z_[a]} + wa2.cross(ra);
        const Vec3 vb_after = Vec3{vel_x_[b], vel_y_[b], vel_z_[b]} + wb2.cross(rb);
        const Vec3 rv_after = vb_after - va_after;
        Vec3 t1{};
        Vec3 t2{};
        compute_tangent_basis(c.normal, t1, t2);
        const Vec3 ang_t1a = (sleeping_[a] != 0u) ? Vec3{} : inv_inertia_mul(a, ra.cross(t1)).cross(ra);
        const Vec3 ang_t1b = (sleeping_[b] != 0u) ? Vec3{} : inv_inertia_mul(b, rb.cross(t1)).cross(rb);
        const Vec3 ang_t2a = (sleeping_[a] != 0u) ? Vec3{} : inv_inertia_mul(a, ra.cross(t2)).cross(ra);
        const Vec3 ang_t2b = (sleeping_[b] != 0u) ? Vec3{} : inv_inertia_mul(b, rb.cross(t2)).cross(rb);
        const f32 denom_t1 = im_sum + t1.dot(ang_t1a + ang_t1b);
        const f32 denom_t2 = im_sum + t2.dot(ang_t2a + ang_t2b);
        f32 new_jt1 = accum_jt1 + (denom_t1 > 1e-12f ? (-rv_after.dot(t1) / denom_t1) : 0.0f);
        f32 new_jt2 = accum_jt2 + (denom_t2 > 1e-12f ? (-rv_after.dot(t2) / denom_t2) : 0.0f);
        const f32 max_jt = c.impulse * mu;
        const f32 jt_sq = new_jt1 * new_jt1 + new_jt2 * new_jt2;
        if (jt_sq > max_jt * max_jt) {
            const f32 s = max_jt / std::sqrt(jt_sq);
            new_jt1 *= s;
            new_jt2 *= s;
        }
        const f32 applied_jt1 = new_jt1 - accum_jt1;
        const f32 applied_jt2 = new_jt2 - accum_jt2;
        accum_jt1 = new_jt1;
        accum_jt2 = new_jt2;

        const Vec3 imp_t = t1 * applied_jt1 + t2 * applied_jt2;
        vel_x_[a] -= imp_t.x * ima;
        vel_y_[a] -= imp_t.y * ima;
        vel_z_[a] -= imp_t.z * ima;
        vel_x_[b] += imp_t.x * imb;
        vel_y_[b] += imp_t.y * imb;
        vel_z_[b] += imp_t.z * imb;

        if (sleeping_[a] == 0u) {
            const Vec3 dwa = inv_inertia_mul(a, ra.cross(imp_t));
            ang_vel_x_[a] -= dwa.x;
            ang_vel_y_[a] -= dwa.y;
            ang_vel_z_[a] -= dwa.z;
        }
        if (sleeping_[b] == 0u) {
            const Vec3 dwb = inv_inertia_mul(b, rb.cross(imp_t));
            ang_vel_x_[b] += dwb.x;
            ang_vel_y_[b] += dwb.y;
            ang_vel_z_[b] += dwb.z;
        }
    }

    void resolve_position_contact(const Contact3D& c) noexcept {
        const u32 a = c.body_a;
        const u32 b = c.body_b;
        const f32 ima = (sleeping_[a] != 0u || is_kinematic_[a] != 0u) ? 0.0f : inv_mass_[a];
        const f32 imb = (sleeping_[b] != 0u || is_kinematic_[b] != 0u) ? 0.0f : inv_mass_[b];
        const f32 im_sum = ima + imb;
        if (im_sum <= 0.0f) {
            return;
        }
        constexpr f32 kSlop = 0.0005f;
        constexpr f32 kPercent = 0.85f;
        const f32 pen_excess = c.penetration - kSlop;
        if (pen_excess <= 0.0f) {
            return;
        }
        const f32 mag = (pen_excess * kPercent) / im_sum;
        const Vec3 corr = c.normal * mag;
        pos_x_[a] -= corr.x * ima;
        pos_y_[a] -= corr.y * ima;
        pos_z_[a] -= corr.z * ima;
        pos_x_[b] += corr.x * imb;
        pos_y_[b] += corr.y * imb;
        pos_z_[b] += corr.z * imb;
    }

    void solve_joints_spring(f32 dt) noexcept {
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            const Joint3D& joint = joints_[i];
            if (joint.active == 0u || joint.kind != 1u) {
                continue;
            }
            const u32 body_a = joint.body_a;
            const u32 body_b = joint.body_b;
            if (!is_active(body_a) || !is_active(body_b)) {
                continue;
            }
            const bool body_a_dynamic =
                (is_static_[body_a] == 0u && is_kinematic_[body_a] == 0u && inv_mass_[body_a] > 0.0f);
            const bool body_b_dynamic =
                (is_static_[body_b] == 0u && is_kinematic_[body_b] == 0u && inv_mass_[body_b] > 0.0f);
            if (!body_a_dynamic && !body_b_dynamic) {
                continue;
            }

            const Quat rot_a{rot_x_[body_a], rot_y_[body_a], rot_z_[body_a], rot_w_[body_a]};
            const Quat rot_b{rot_x_[body_b], rot_y_[body_b], rot_z_[body_b], rot_w_[body_b]};
            const Vec3 lever_arm_a = rot_a.rotate_vec({joint.anchor_a[0], joint.anchor_a[1], joint.anchor_a[2]});
            const Vec3 lever_arm_b = rot_b.rotate_vec({joint.anchor_b[0], joint.anchor_b[1], joint.anchor_b[2]});
            const Vec3 anchor_world_a{pos_x_[body_a] + lever_arm_a.x, pos_y_[body_a] + lever_arm_a.y, pos_z_[body_a] + lever_arm_a.z};
            const Vec3 anchor_world_b{pos_x_[body_b] + lever_arm_b.x, pos_y_[body_b] + lever_arm_b.y, pos_z_[body_b] + lever_arm_b.z};
            const Vec3 anchor_delta = anchor_world_b - anchor_world_a;
            const f32 anchor_dist = anchor_delta.length();
            if (anchor_dist <= 1e-6f) {
                continue;
            }
            const Vec3 joint_axis = anchor_delta * (1.0f / anchor_dist);

            const Vec3 ang_vel_a{ang_vel_x_[body_a], ang_vel_y_[body_a], ang_vel_z_[body_a]};
            const Vec3 ang_vel_b{ang_vel_x_[body_b], ang_vel_y_[body_b], ang_vel_z_[body_b]};
            const Vec3 anchor_vel_a = Vec3{vel_x_[body_a], vel_y_[body_a], vel_z_[body_a]} + ang_vel_a.cross(lever_arm_a);
            const Vec3 anchor_vel_b = Vec3{vel_x_[body_b], vel_y_[body_b], vel_z_[body_b]} + ang_vel_b.cross(lever_arm_b);
            const f32 relative_vel = (anchor_vel_b - anchor_vel_a).dot(joint_axis);
            const f32 spring_error = anchor_dist - joint.rest_length;
            const f32 spring_force = joint.stiffness * spring_error + joint.damping * relative_vel;
            const f32 impulse_scalar = spring_force * dt;
            if (std::fabs(impulse_scalar) <= 1e-8f) {
                continue;
            }

            const Vec3 impulse_vec = joint_axis * impulse_scalar;
            if (body_a_dynamic) {
                apply_impulse_at_point(body_a, impulse_vec, anchor_world_a);
            }
            if (body_b_dynamic) {
                apply_impulse_at_point(body_b, -impulse_vec, anchor_world_b);
            }
        }
    }

    void solve_joints_distance(f32 dt) noexcept {
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            const Joint3D& joint = joints_[i];
            if (joint.active == 0u || joint.kind != 0u) {
                continue;
            }
            const u32 body_a = joint.body_a;
            const u32 body_b = joint.body_b;
            if (!is_active(body_a) || !is_active(body_b)) {
                continue;
            }
            const bool body_a_dynamic =
                (is_static_[body_a] == 0u && is_kinematic_[body_a] == 0u && inv_mass_[body_a] > 0.0f);
            const bool body_b_dynamic =
                (is_static_[body_b] == 0u && is_kinematic_[body_b] == 0u && inv_mass_[body_b] > 0.0f);
            if (!body_a_dynamic && !body_b_dynamic) {
                continue;
            }

            const Quat rot_a{rot_x_[body_a], rot_y_[body_a], rot_z_[body_a], rot_w_[body_a]};
            const Quat rot_b{rot_x_[body_b], rot_y_[body_b], rot_z_[body_b], rot_w_[body_b]};
            const Vec3 lever_arm_a = rot_a.rotate_vec({joint.anchor_a[0], joint.anchor_a[1], joint.anchor_a[2]});
            const Vec3 lever_arm_b = rot_b.rotate_vec({joint.anchor_b[0], joint.anchor_b[1], joint.anchor_b[2]});
            const Vec3 anchor_world_a{pos_x_[body_a] + lever_arm_a.x, pos_y_[body_a] + lever_arm_a.y, pos_z_[body_a] + lever_arm_a.z};
            const Vec3 anchor_world_b{pos_x_[body_b] + lever_arm_b.x, pos_y_[body_b] + lever_arm_b.y, pos_z_[body_b] + lever_arm_b.z};
            const Vec3 anchor_delta = anchor_world_b - anchor_world_a;
            const f32 anchor_dist = anchor_delta.length();
            if (anchor_dist <= 1e-6f) {
                continue;
            }
            const Vec3 joint_axis = anchor_delta * (1.0f / anchor_dist);
            const f32 distance_error = anchor_dist - joint.rest_length;

            if (std::fabs(distance_error) > 1e-4f) {
                if (body_a_dynamic) {
                    sleeping_[body_a] = 0u;
                    sleep_timer_[body_a] = 0.0f;
                }
                if (body_b_dynamic) {
                    sleeping_[body_b] = 0u;
                    sleep_timer_[body_b] = 0.0f;
                }
            }

            const f32 inv_mass_a = body_a_dynamic ? inv_mass_[body_a] : 0.0f;
            const f32 inv_mass_b = body_b_dynamic ? inv_mass_[body_b] : 0.0f;
            const f32 inv_mass_sum = inv_mass_a + inv_mass_b;
            if (inv_mass_sum <= 0.0f) {
                continue;
            }

            const Vec3 ang_term_a =
                body_a_dynamic ? inv_inertia_mul(body_a, lever_arm_a.cross(joint_axis)).cross(lever_arm_a) : Vec3{};
            const Vec3 ang_term_b =
                body_b_dynamic ? inv_inertia_mul(body_b, lever_arm_b.cross(joint_axis)).cross(lever_arm_b) : Vec3{};
            const f32 eff_mass_inv = inv_mass_sum + joint_axis.dot(ang_term_a + ang_term_b);
            if (eff_mass_inv <= 1e-12f) {
                continue;
            }

            // Baumgarte stabilization feeds a fraction of the positional drift back into the
            // velocity constraint as a bias term (beta * error / dt) so the joint removes
            // constraint drift smoothly over subsequent steps without high-frequency jitter.
            const Vec3 ang_vel_a{ang_vel_x_[body_a], ang_vel_y_[body_a], ang_vel_z_[body_a]};
            const Vec3 ang_vel_b{ang_vel_x_[body_b], ang_vel_y_[body_b], ang_vel_z_[body_b]};
            const Vec3 anchor_vel_a = Vec3{vel_x_[body_a], vel_y_[body_a], vel_z_[body_a]} + ang_vel_a.cross(lever_arm_a);
            const Vec3 anchor_vel_b = Vec3{vel_x_[body_b], vel_y_[body_b], vel_z_[body_b]} + ang_vel_b.cross(lever_arm_b);
            const f32 relative_vel = (anchor_vel_b - anchor_vel_a).dot(joint_axis);
            const f32 baumgarte = (joint.stiffness > 0.0f) ? clamp_f32(joint.stiffness, 0.0f, 1.0f) : 0.25f;
            const f32 bias = (dt > 1e-6f) ? (baumgarte * distance_error / dt) : 0.0f;
            const f32 impulse_scalar = (relative_vel + bias) / eff_mass_inv;
            const Vec3 impulse_vec = joint_axis * impulse_scalar;
            if (body_a_dynamic) {
                apply_impulse_at_point(body_a, impulse_vec, anchor_world_a);
            }
            if (body_b_dynamic) {
                apply_impulse_at_point(body_b, -impulse_vec, anchor_world_b);
            }

            // Direct positional correction for tight distance locking.
            if (std::fabs(distance_error) > 1e-4f) {
                constexpr f32 kPosPercent = 0.5f;
                const f32 corr_mag = (distance_error * kPosPercent) / inv_mass_sum;
                const Vec3 correction = joint_axis * corr_mag;
                if (body_a_dynamic) {
                    pos_x_[body_a] += correction.x * inv_mass_a;
                    pos_y_[body_a] += correction.y * inv_mass_a;
                    pos_z_[body_a] += correction.z * inv_mass_a;
                }
                if (body_b_dynamic) {
                    pos_x_[body_b] -= correction.x * inv_mass_b;
                    pos_y_[body_b] -= correction.y * inv_mass_b;
                    pos_z_[body_b] -= correction.z * inv_mass_b;
                }
            }
        }
    }

    void solve_joints_extended(f32 dt) noexcept {
        constexpr f32 kPi = 3.14159265358979323846f;
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            const Joint3D& joint = joints_[i];
            if (joint.active == 0u || joint.kind < 2u || joint.kind > 4u) {
                continue;
            }
            const u32 body_a = joint.body_a;
            const u32 body_b = joint.body_b;
            if (!is_active(body_a) || !is_active(body_b)) {
                continue;
            }
            const bool body_a_dynamic =
                (is_static_[body_a] == 0u && is_kinematic_[body_a] == 0u && inv_mass_[body_a] > 0.0f);
            const bool body_b_dynamic =
                (is_static_[body_b] == 0u && is_kinematic_[body_b] == 0u && inv_mass_[body_b] > 0.0f);
            if (!body_a_dynamic && !body_b_dynamic) {
                continue;
            }

            const f32 inv_mass_a = body_a_dynamic ? inv_mass_[body_a] : 0.0f;
            const f32 inv_mass_b = body_b_dynamic ? inv_mass_[body_b] : 0.0f;
            const f32 inv_mass_sum = inv_mass_a + inv_mass_b;
            if (inv_mass_sum <= 0.0f) {
                continue;
            }

            const Quat rot_a{rot_x_[body_a], rot_y_[body_a], rot_z_[body_a], rot_w_[body_a]};
            const Quat rot_b{rot_x_[body_b], rot_y_[body_b], rot_z_[body_b], rot_w_[body_b]};
            const Vec3 lever_arm_a = rot_a.rotate_vec({joint.anchor_a[0], joint.anchor_a[1], joint.anchor_a[2]});
            const Vec3 lever_arm_b = rot_b.rotate_vec({joint.anchor_b[0], joint.anchor_b[1], joint.anchor_b[2]});
            const Vec3 anchor_world_a{pos_x_[body_a] + lever_arm_a.x, pos_y_[body_a] + lever_arm_a.y, pos_z_[body_a] + lever_arm_a.z};
            const Vec3 anchor_world_b{pos_x_[body_b] + lever_arm_b.x, pos_y_[body_b] + lever_arm_b.y, pos_z_[body_b] + lever_arm_b.z};
            const Vec3 anchor_delta = anchor_world_b - anchor_world_a;

            Vec3 local_axis{joint.axis[0], joint.axis[1], joint.axis[2]};
            if (local_axis.length_sq() <= 1e-12f) {
                local_axis = {0.0f, 1.0f, 0.0f};
            } else {
                local_axis = local_axis.normalized();
            }
            const Vec3 world_axis = rot_a.rotate_vec(local_axis).normalized();

            auto pin_anchor_vector = [&](Vec3 error_vec) noexcept {
                const f32 error_len = error_vec.length();
                if (error_len <= 1e-5f) {
                    return;
                }
                const Vec3 err_dir = error_vec * (1.0f / error_len);
                const Vec3 ang_term_a =
                    body_a_dynamic ? inv_inertia_mul(body_a, lever_arm_a.cross(err_dir)).cross(lever_arm_a) : Vec3{};
                const Vec3 ang_term_b =
                    body_b_dynamic ? inv_inertia_mul(body_b, lever_arm_b.cross(err_dir)).cross(lever_arm_b) : Vec3{};
                const f32 eff_mass_inv = inv_mass_sum + err_dir.dot(ang_term_a + ang_term_b);
                if (eff_mass_inv > 1e-12f) {
                    const Vec3 ang_vel_a{ang_vel_x_[body_a], ang_vel_y_[body_a], ang_vel_z_[body_a]};
                    const Vec3 ang_vel_b{ang_vel_x_[body_b], ang_vel_y_[body_b], ang_vel_z_[body_b]};
                    const Vec3 anchor_vel_a = Vec3{vel_x_[body_a], vel_y_[body_a], vel_z_[body_a]} + ang_vel_a.cross(lever_arm_a);
                    const Vec3 anchor_vel_b = Vec3{vel_x_[body_b], vel_y_[body_b], vel_z_[body_b]} + ang_vel_b.cross(lever_arm_b);
                    const f32 rel_vel = (anchor_vel_b - anchor_vel_a).dot(err_dir);
                    const f32 baumgarte = (joint.stiffness > 0.0f) ? clamp_f32(joint.stiffness, 0.0f, 1.0f) : 0.25f;
                    const f32 bias = (dt > 1e-6f) ? (baumgarte * error_len / dt) : 0.0f;
                    const Vec3 imp = err_dir * ((rel_vel + bias) / eff_mass_inv);
                    if (body_a_dynamic) {
                        apply_impulse_at_point(body_a, imp, anchor_world_a);
                    }
                    if (body_b_dynamic) {
                        apply_impulse_at_point(body_b, -imp, anchor_world_b);
                    }
                }
                constexpr f32 kPosPercent = 0.5f;
                const Vec3 corr = err_dir * ((error_len * kPosPercent) / inv_mass_sum);
                if (body_a_dynamic) {
                    pos_x_[body_a] += corr.x * inv_mass_a;
                    pos_y_[body_a] += corr.y * inv_mass_a;
                    pos_z_[body_a] += corr.z * inv_mass_a;
                }
                if (body_b_dynamic) {
                    pos_x_[body_b] -= corr.x * inv_mass_b;
                    pos_y_[body_b] -= corr.y * inv_mass_b;
                    pos_z_[body_b] -= corr.z * inv_mass_b;
                }
            };

            auto damp_angular_vector = [&](Vec3 target_delta_w) noexcept {
                const f32 delta_len = target_delta_w.length();
                if (delta_len <= 1e-6f) {
                    return;
                }
                const Vec3 w_dir = target_delta_w * (1.0f / delta_len);
                const f32 eff_inv_a = body_a_dynamic ? w_dir.dot(inv_inertia_mul(body_a, w_dir)) : 0.0f;
                const f32 eff_inv_b = body_b_dynamic ? w_dir.dot(inv_inertia_mul(body_b, w_dir)) : 0.0f;
                const f32 eff_inv_sum = eff_inv_a + eff_inv_b;
                if (eff_inv_sum <= 1e-12f) {
                    return;
                }
                const Vec3 ang_imp = w_dir * (delta_len / eff_inv_sum);
                if (body_a_dynamic) {
                    const Vec3 dwa = inv_inertia_mul(body_a, ang_imp);
                    ang_vel_x_[body_a] += dwa.x;
                    ang_vel_y_[body_a] += dwa.y;
                    ang_vel_z_[body_a] += dwa.z;
                }
                if (body_b_dynamic) {
                    const Vec3 dwb = inv_inertia_mul(body_b, ang_imp);
                    ang_vel_x_[body_b] -= dwb.x;
                    ang_vel_y_[body_b] -= dwb.y;
                    ang_vel_z_[body_b] -= dwb.z;
                }
            };

            if (joint.kind == 2u) {
                // Fixed joint: lock world anchors together and damp all relative angular velocity.
                pin_anchor_vector(anchor_delta);
                const Vec3 ang_vel_a{ang_vel_x_[body_a], ang_vel_y_[body_a], ang_vel_z_[body_a]};
                const Vec3 ang_vel_b{ang_vel_x_[body_b], ang_vel_y_[body_b], ang_vel_z_[body_b]};
                damp_angular_vector(ang_vel_b - ang_vel_a);
            } else if (joint.kind == 3u) {
                // Hinge joint: pin anchors, block perpendicular angular velocity, optional motor & twist limits.
                pin_anchor_vector(anchor_delta);
                const Vec3 ang_vel_a{ang_vel_x_[body_a], ang_vel_y_[body_a], ang_vel_z_[body_a]};
                const Vec3 ang_vel_b{ang_vel_x_[body_b], ang_vel_y_[body_b], ang_vel_z_[body_b]};
                const Vec3 rel_w = ang_vel_b - ang_vel_a;
                const f32 rel_w_along = rel_w.dot(world_axis);
                const Vec3 rel_w_perp = rel_w - world_axis * rel_w_along;
                damp_angular_vector(rel_w_perp);

                const f32 eff_inv_axis =
                    (body_a_dynamic ? world_axis.dot(inv_inertia_mul(body_a, world_axis)) : 0.0f) +
                    (body_b_dynamic ? world_axis.dot(inv_inertia_mul(body_b, world_axis)) : 0.0f);

                if (joint.max_motor_force > 0.0f && eff_inv_axis > 1e-12f) {
                    const f32 vel_error = joint.motor_speed - rel_w_along;
                    const f32 max_imp = joint.max_motor_force * dt;
                    const f32 motor_imp = clamp_f32(vel_error / eff_inv_axis, -max_imp, max_imp);
                    const Vec3 imp_vec = world_axis * motor_imp;
                    if (body_a_dynamic) {
                        const Vec3 dwa = inv_inertia_mul(body_a, imp_vec);
                        ang_vel_x_[body_a] -= dwa.x;
                        ang_vel_y_[body_a] -= dwa.y;
                        ang_vel_z_[body_a] -= dwa.z;
                    }
                    if (body_b_dynamic) {
                        const Vec3 dwb = inv_inertia_mul(body_b, imp_vec);
                        ang_vel_x_[body_b] += dwb.x;
                        ang_vel_y_[body_b] += dwb.y;
                        ang_vel_z_[body_b] += dwb.z;
                    }
                }

                if (joint.min_limit <= joint.max_limit && eff_inv_axis > 1e-12f) {
                    const Quat rel_q = (rot_a.conjugate() * rot_b).normalized();
                    const f32 sin_half = Vec3{rel_q.x, rel_q.y, rel_q.z}.dot(local_axis);
                    f32 twist_angle = 2.0f * std::atan2(sin_half, rel_q.w);
                    if (twist_angle > kPi) {
                        twist_angle -= 2.0f * kPi;
                    } else if (twist_angle < -kPi) {
                        twist_angle += 2.0f * kPi;
                    }

                    f32 limit_err = 0.0f;
                    if (twist_angle < joint.min_limit) {
                        limit_err = joint.min_limit - twist_angle;
                    } else if (twist_angle > joint.max_limit) {
                        limit_err = joint.max_limit - twist_angle;
                    }
                    if (limit_err != 0.0f) {
                        const f32 bias = (dt > 1e-6f) ? (0.2f * limit_err / dt) : 0.0f;
                        const bool pushing_out =
                            (limit_err > 0.0f && rel_w_along < 0.0f) ||
                            (limit_err < 0.0f && rel_w_along > 0.0f);
                        const f32 desired_dw = pushing_out ? (bias - rel_w_along) : bias;
                        const Vec3 imp_vec = world_axis * (desired_dw / eff_inv_axis);
                        if (body_a_dynamic) {
                            const Vec3 dwa = inv_inertia_mul(body_a, imp_vec);
                            ang_vel_x_[body_a] -= dwa.x;
                            ang_vel_y_[body_a] -= dwa.y;
                            ang_vel_z_[body_a] -= dwa.z;
                        }
                        if (body_b_dynamic) {
                            const Vec3 dwb = inv_inertia_mul(body_b, imp_vec);
                            ang_vel_x_[body_b] += dwb.x;
                            ang_vel_y_[body_b] += dwb.y;
                            ang_vel_z_[body_b] += dwb.z;
                        }
                    }
                }
            } else {
                // Slider joint: constrain offset perpendicular to axis, optional motor & linear limits.
                const f32 proj_s = anchor_delta.dot(world_axis);
                const Vec3 perp_delta = anchor_delta - world_axis * proj_s;
                pin_anchor_vector(perp_delta);

                if (joint.max_motor_force > 0.0f) {
                    const Vec3 ang_vel_a{ang_vel_x_[body_a], ang_vel_y_[body_a], ang_vel_z_[body_a]};
                    const Vec3 ang_vel_b{ang_vel_x_[body_b], ang_vel_y_[body_b], ang_vel_z_[body_b]};
                    const Vec3 anchor_vel_a = Vec3{vel_x_[body_a], vel_y_[body_a], vel_z_[body_a]} + ang_vel_a.cross(lever_arm_a);
                    const Vec3 anchor_vel_b = Vec3{vel_x_[body_b], vel_y_[body_b], vel_z_[body_b]} + ang_vel_b.cross(lever_arm_b);
                    const f32 rel_vel = (anchor_vel_b - anchor_vel_a).dot(world_axis);
                    const f32 vel_error = joint.motor_speed - rel_vel;
                    const f32 max_imp = joint.max_motor_force * dt;
                    const f32 motor_imp = clamp_f32(vel_error / inv_mass_sum, -max_imp, max_imp);
                    const Vec3 imp_vec = world_axis * motor_imp;
                    if (body_a_dynamic) {
                        apply_impulse_at_point(body_a, -imp_vec, anchor_world_a);
                    }
                    if (body_b_dynamic) {
                        apply_impulse_at_point(body_b, imp_vec, anchor_world_b);
                    }
                }

                if (joint.min_limit <= joint.max_limit) {
                    f32 limit_err = 0.0f;
                    if (proj_s < joint.min_limit) {
                        limit_err = proj_s - joint.min_limit;  // negative
                    } else if (proj_s > joint.max_limit) {
                        limit_err = proj_s - joint.max_limit;  // positive
                    }
                    if (limit_err != 0.0f) {
                        pin_anchor_vector(world_axis * limit_err);
                    }
                }
            }
        }
    }

    static bool ray_vs_obb(Vec3 origin,
                           Vec3 dir,
                           f32 max_dist,
                           const OBB3DData& obb,
                           f32& out_t,
                           Vec3& out_normal) noexcept {
        const Vec3 rel = origin - obb.center;
        const Vec3 local_o{
            rel.dot(obb.axes[0]),
            rel.dot(obb.axes[1]),
            rel.dot(obb.axes[2]),
        };
        const Vec3 local_d{
            dir.dot(obb.axes[0]),
            dir.dot(obb.axes[1]),
            dir.dot(obb.axes[2]),
        };
        const AABB3 local_box{
            {-obb.half_extents[0], -obb.half_extents[1], -obb.half_extents[2]},
            {obb.half_extents[0], obb.half_extents[1], obb.half_extents[2]},
        };
        f32 t = 0.0f;
        Vec3 local_n{};
        if (!ray_vs_aabb(local_o, local_d, max_dist, local_box, t, local_n)) {
            return false;
        }
        out_t = t;
        out_normal = (obb.axes[0] * local_n.x + obb.axes[1] * local_n.y + obb.axes[2] * local_n.z).normalized();
        return true;
    }

    static bool ray_vs_aabb(Vec3 origin,
                            Vec3 dir,
                            f32 max_dist,
                            const AABB3& box,
                            f32& out_t,
                            Vec3& out_normal) noexcept {
        if (!std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z) ||
            !std::isfinite(dir.x) || !std::isfinite(dir.y) || !std::isfinite(dir.z) ||
            !std::isfinite(max_dist) || max_dist < 0.0f) {
            return false;
        }

        f32 tmin = 0.0f;
        f32 tmax = max_dist;
        Vec3 hit_n{0.0f, 1.0f, 0.0f};
        bool hit_face_set = false;

        const f32 o[3] = {origin.x, origin.y, origin.z};
        const f32 d[3] = {dir.x, dir.y, dir.z};
        const f32 bmin[3] = {box.min.x, box.min.y, box.min.z};
        const f32 bmax[3] = {box.max.x, box.max.y, box.max.z};

        for (u32 axis = 0u; axis < 3u; ++axis) {
            if (!std::isfinite(bmin[axis]) || !std::isfinite(bmax[axis])) {
                return false;
            }
            if (std::fabs(d[axis]) < 1e-8f) {
                if (!(o[axis] >= bmin[axis] && o[axis] <= bmax[axis])) {
                    return false;
                }
            } else {
                const f32 inv_d = 1.0f / d[axis];
                f32 t1 = (bmin[axis] - o[axis]) * inv_d;
                f32 t2 = (bmax[axis] - o[axis]) * inv_d;
                if (!std::isfinite(t1) || !std::isfinite(t2)) {
                    return false;
                }
                f32 sign = -1.0f;
                if (t1 > t2) {
                    const f32 tmp = t1;
                    t1 = t2;
                    t2 = tmp;
                    sign = 1.0f;
                }
                if (t1 > tmin) {
                    tmin = t1;
                    hit_face_set = true;
                    hit_n = {
                        axis == 0u ? sign : 0.0f,
                        axis == 1u ? sign : 0.0f,
                        axis == 2u ? sign : 0.0f,
                    };
                }
                if (t2 < tmax) {
                    tmax = t2;
                }
                if (!(tmin <= tmax)) {
                    return false;
                }
            }
        }

        if (!hit_face_set) {
            // Origin is inside the AABB: return outward normal of the nearest face.
            f32 min_d = o[0] - bmin[0];
            hit_n = {-1.0f, 0.0f, 0.0f};
            if (bmax[0] - o[0] < min_d) { min_d = bmax[0] - o[0]; hit_n = {1.0f, 0.0f, 0.0f}; }
            if (o[1] - bmin[1] < min_d) { min_d = o[1] - bmin[1]; hit_n = {0.0f, -1.0f, 0.0f}; }
            if (bmax[1] - o[1] < min_d) { min_d = bmax[1] - o[1]; hit_n = {0.0f, 1.0f, 0.0f}; }
            if (o[2] - bmin[2] < min_d) { min_d = o[2] - bmin[2]; hit_n = {0.0f, 0.0f, -1.0f}; }
            if (bmax[2] - o[2] < min_d) { hit_n = {0.0f, 0.0f, 1.0f}; }
        }

        out_t = tmin;
        out_normal = hit_n;
        return true;
    }

    static bool ray_vs_sphere(Vec3 origin,
                              Vec3 dir,
                              f32 max_dist,
                              const Sphere& s,
                              f32& out_t,
                              Vec3& out_normal) noexcept {
        const Vec3 oc = origin - s.center;
        const f32 b = oc.dot(dir);
        const f32 c = oc.length_sq() - s.radius * s.radius;
        if (c <= 0.0f) {
            out_t = 0.0f;
            const Vec3 n = oc.normalized();
            out_normal = n.length_sq() > 0.0f ? n : -dir;
            return true;
        }
        if (b > 0.0f) {
            return false;
        }
        const f32 disc = b * b - c;
        if (disc < 0.0f) {
            return false;
        }
        const f32 t = -b - std::sqrt(disc);
        if (t < 0.0f || t > max_dist) {
            return false;
        }
        out_t = t;
        const Vec3 p = origin + dir * t;
        out_normal = (p - s.center).normalized();
        return true;
    }

    static bool ray_vs_capsule(Vec3 origin,
                               Vec3 dir,
                               f32 max_dist,
                               const Capsule& cap,
                               f32& out_t,
                               Vec3& out_normal) noexcept {
        const f32 hs = cap.half_segment();
        if (hs <= 1e-6f) {
            return ray_vs_sphere(origin, dir, max_dist, Sphere{cap.center, cap.radius}, out_t, out_normal);
        }

        bool hit = false;
        f32 best_t = max_dist;
        Vec3 best_n{};

        // 1. Test infinite vertical cylinder within [y_lo, y_hi].
        const f32 y_lo = cap.center.y - hs;
        const f32 y_hi = cap.center.y + hs;
        const f32 ox = origin.x - cap.center.x;
        const f32 oz = origin.z - cap.center.z;
        const f32 a = dir.x * dir.x + dir.z * dir.z;
        const f32 b = ox * dir.x + oz * dir.z;
        const f32 c = ox * ox + oz * oz - cap.radius * cap.radius;
        if (c <= 0.0f && origin.y >= y_lo && origin.y <= y_hi) {
            out_t = 0.0f;
            const Vec3 radial = Vec3{ox, 0.0f, oz}.normalized();
            out_normal = radial.length_sq() > 0.0f ? radial : -dir;
            return true;
        }
        if (a > 1e-12f) {
            const f32 disc = b * b - a * c;
            if (disc >= 0.0f) {
                const f32 t = (-b - std::sqrt(disc)) / a;
                if (t >= 0.0f && t <= best_t) {
                    const f32 py = origin.y + dir.y * t;
                    if (py >= y_lo && py <= y_hi) {
                        hit = true;
                        best_t = t;
                        const Vec3 hp = origin + dir * t;
                        best_n = Vec3{hp.x - cap.center.x, 0.0f, hp.z - cap.center.z}.normalized();
                    }
                }
            }
        }

        // 2. Test bottom and top hemisphere end-caps.
        f32 cap_t = 0.0f;
        Vec3 cap_n{};
        if (ray_vs_sphere(origin, dir, best_t, Sphere{cap.segment_a(), cap.radius}, cap_t, cap_n)) {
            if (!hit || cap_t < best_t) {
                hit = true;
                best_t = cap_t;
                best_n = cap_n;
            }
        }
        if (ray_vs_sphere(origin, dir, best_t, Sphere{cap.segment_b(), cap.radius}, cap_t, cap_n)) {
            if (!hit || cap_t < best_t) {
                hit = true;
                best_t = cap_t;
                best_n = cap_n;
            }
        }

        if (hit) {
            out_t = best_t;
            out_normal = best_n;
        }
        return hit;
    }

    f32* pos_x_ = nullptr;
    f32* pos_y_ = nullptr;
    f32* pos_z_ = nullptr;
    f32* vel_x_ = nullptr;
    f32* vel_y_ = nullptr;
    f32* vel_z_ = nullptr;
    f32* rot_x_ = nullptr;
    f32* rot_y_ = nullptr;
    f32* rot_z_ = nullptr;
    f32* rot_w_ = nullptr;
    f32* ang_vel_x_ = nullptr;
    f32* ang_vel_y_ = nullptr;
    f32* ang_vel_z_ = nullptr;
    f32* force_x_ = nullptr;
    f32* force_y_ = nullptr;
    f32* force_z_ = nullptr;
    f32* torque_x_ = nullptr;
    f32* torque_y_ = nullptr;
    f32* torque_z_ = nullptr;
    f32* inv_inertia_x_ = nullptr;
    f32* inv_inertia_y_ = nullptr;
    f32* inv_inertia_z_ = nullptr;
    f32* hx_ = nullptr;
    f32* hy_ = nullptr;
    f32* hz_ = nullptr;
    f32* radius_ = nullptr;
    f32* height_ = nullptr;
    f32* inv_mass_ = nullptr;
    f32* restitution_ = nullptr;
    f32* friction_ = nullptr;
    u32* layer_mask_ = nullptr;
    u32* collide_mask_ = nullptr;
    u8* shape_ = nullptr;
    u8* is_static_ = nullptr;
    u8* is_trigger_ = nullptr;
    u8* is_kinematic_ = nullptr;
    u8* enable_ccd_ = nullptr;
    f32* gravity_scale_ = nullptr;
    u8* sleeping_ = nullptr;
    f32* sleep_timer_ = nullptr;
    u8* active_ = nullptr;
    u32* free_list_ = nullptr;
    u32* generation_ = nullptr;

    const f32* terrain_heights_ = nullptr;
    u32 terrain_grid_x_ = 0u;
    u32 terrain_grid_z_ = 0u;
    f32 terrain_cell_size_ = 1.0f;

    Contact3D last_step_contacts_[kMaxLastStepContacts]{};
    u32 last_step_contact_count_ = 0u;

    Joint3D joints_[kMaxJoints]{};
    u32 next_joint_id_ = 1u;

    u32 capacity_ = 0u;
    u32 high_water_ = 0u;
    u32 active_count_ = 0u;
    u32 free_count_ = 0u;
};

}  // namespace geai::physics3d
