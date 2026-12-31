#pragma once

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
    u32 kind = 0u;  // 0 = distance, 1 = spring
    u8 active = 0u;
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
            !shape_ || !is_static_ || !is_trigger_ || !sleeping_ || !sleep_timer_ ||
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
        std::memset(active_, 0, n);
        std::memset(sleeping_, 0, n);
        std::memset(sleep_timer_, 0, n * sizeof(f32));
        std::memset(generation_, 0, n * sizeof(u32));
        std::memset(joints_, 0, sizeof(joints_));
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
            std::memset(active_, 0, n);
            std::memset(sleeping_, 0, n);
            std::memset(sleep_timer_, 0, n * sizeof(f32));
        }
        std::memset(joints_, 0, sizeof(joints_));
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

        pos_x_[id] = desc.pos.x;
        pos_y_[id] = desc.pos.y;
        pos_z_[id] = desc.pos.z;
        vel_x_[id] = desc.vel.x;
        vel_y_[id] = desc.vel.y;
        vel_z_[id] = desc.vel.z;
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
        hx_[id] = desc.half_extents.x > 0.0f ? desc.half_extents.x : 0.001f;
        hy_[id] = desc.half_extents.y > 0.0f ? desc.half_extents.y : 0.001f;
        hz_[id] = desc.half_extents.z > 0.0f ? desc.half_extents.z : 0.001f;
        radius_[id] = desc.radius > 0.0f ? desc.radius : 0.001f;
        height_[id] = desc.height > 0.0f ? desc.height : 0.001f;
        inv_mass_[id] = (desc.is_static != 0u || desc.inv_mass <= 0.0f) ? 0.0f : desc.inv_mass;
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
        restitution_[id] = clamp_f32(desc.restitution, 0.0f, 1.0f);
        friction_[id] = desc.friction > 0.0f ? desc.friction : 0.0f;
        layer_mask_[id] = desc.layer_mask;
        collide_mask_[id] = desc.collide_mask;
        shape_[id] = static_cast<u8>(desc.shape);
        is_static_[id] = desc.is_static != 0u ? 1u : 0u;
        is_trigger_[id] = desc.is_trigger != 0u ? 1u : 0u;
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
        pos_x_[id] = p.x;
        pos_y_[id] = p.y;
        pos_z_[id] = p.z;
    }

    void set_velocity(u32 id, Vec3 v) noexcept {
        if (!is_active(id)) {
            return;
        }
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

    bool add_force(u32 body_id, f32 fx, f32 fy, f32 fz) noexcept {
        if (!is_active(body_id) || is_static_[body_id] != 0u || inv_mass_[body_id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
            return false;
        }
        force_x_[body_id] += fx;
        force_y_[body_id] += fy;
        force_z_[body_id] += fz;
        if (fx != 0.0f || fy != 0.0f || fz != 0.0f) {
            sleeping_[body_id] = 0u;
            sleep_timer_[body_id] = 0.0f;
        }
        return true;
    }

    bool add_torque(u32 body_id, f32 tx, f32 ty, f32 tz) noexcept {
        if (!is_active(body_id) || is_static_[body_id] != 0u || inv_mass_[body_id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) {
            return false;
        }
        torque_x_[body_id] += tx;
        torque_y_[body_id] += ty;
        torque_z_[body_id] += tz;
        if (tx != 0.0f || ty != 0.0f || tz != 0.0f) {
            sleeping_[body_id] = 0u;
            sleep_timer_[body_id] = 0.0f;
        }
        return true;
    }

    bool apply_impulse_at_point(u32 id, Vec3 impulse, Vec3 world_point) noexcept {
        if (!is_active(id) || is_static_[id] != 0u || inv_mass_[id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(impulse.x) || !std::isfinite(impulse.y) || !std::isfinite(impulse.z) ||
            !std::isfinite(world_point.x) || !std::isfinite(world_point.y) || !std::isfinite(world_point.z)) {
            return false;
        }
        sleeping_[id] = 0u;
        sleep_timer_[id] = 0.0f;

        const f32 im = inv_mass_[id];
        vel_x_[id] += impulse.x * im;
        vel_y_[id] += impulse.y * im;
        vel_z_[id] += impulse.z * im;

        const Vec3 r{
            world_point.x - pos_x_[id],
            world_point.y - pos_y_[id],
            world_point.z - pos_z_[id],
        };
        const Vec3 dw = inv_inertia_mul(id, r.cross(impulse));
        ang_vel_x_[id] += dw.x;
        ang_vel_y_[id] += dw.y;
        ang_vel_z_[id] += dw.z;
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

    u32 add_joint(const Joint3D& desc) noexcept {
        if (!is_active(desc.body_a) || !is_active(desc.body_b) || desc.body_a == desc.body_b) {
            return 0u;
        }
        if (desc.kind > 1u ||
            !std::isfinite(desc.rest_length) || !std::isfinite(desc.stiffness) || !std::isfinite(desc.damping) ||
            !std::isfinite(desc.anchor_a[0]) || !std::isfinite(desc.anchor_a[1]) || !std::isfinite(desc.anchor_a[2]) ||
            !std::isfinite(desc.anchor_b[0]) || !std::isfinite(desc.anchor_b[1]) || !std::isfinite(desc.anchor_b[2])) {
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

        // Gather active IDs in strictly ascending deterministic order and integrate dynamic bodies.
        u32 n_active = 0u;
        for (u32 id = 0u; id < high_water_; ++id) {
            if (active_[id] == 0u) {
                continue;
            }
            if (is_static_[id] == 0u && inv_mass_[id] > 0.0f && sleeping_[id] == 0u) {
                const f32 im = inv_mass_[id];
                vel_x_[id] += (gravity.x + force_x_[id] * im) * dt;
                vel_y_[id] += (gravity.y + force_y_[id] * im) * dt;
                vel_z_[id] += (gravity.z + force_z_[id] * im) * dt;
                pos_x_[id] += vel_x_[id] * dt;
                pos_y_[id] += vel_y_[id] * dt;
                pos_z_[id] += vel_z_[id] * dt;

                const f32 tx = torque_x_[id];
                const f32 ty = torque_y_[id];
                const f32 tz = torque_z_[id];
                if (tx != 0.0f || ty != 0.0f || tz != 0.0f) {
                    const Vec3 dw = inv_inertia_mul(id, {tx, ty, tz});
                    ang_vel_x_[id] += dw.x * dt;
                    ang_vel_y_[id] += dw.y * dt;
                    ang_vel_z_[id] += dw.z * dt;
                }

                const f32 wx = ang_vel_x_[id];
                const f32 wy = ang_vel_y_[id];
                const f32 wz = ang_vel_z_[id];
                if (wx != 0.0f || wy != 0.0f || wz != 0.0f) {
                    const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
                    const Quat omega_q{wx, wy, wz, 0.0f};
                    const Quat dq = omega_q * q;
                    const f32 half_dt = 0.5f * dt;
                    const Quat q_new = Quat{
                        q.x + dq.x * half_dt,
                        q.y + dq.y * half_dt,
                        q.z + dq.z * half_dt,
                        q.w + dq.w * half_dt,
                    }.normalized();
                    rot_x_[id] = q_new.x;
                    rot_y_[id] = q_new.y;
                    rot_z_[id] = q_new.z;
                    rot_w_[id] = q_new.w;
                }
            }
            force_x_[id] = 0.0f;
            force_y_[id] = 0.0f;
            force_z_[id] = 0.0f;
            torque_x_[id] = 0.0f;
            torque_y_[id] = 0.0f;
            torque_z_[id] = 0.0f;
            active_ids[n_active] = id;
            bounds[n_active] = body_aabb(id);
            ++n_active;
        }

        // Solve active spring joints (Hooke's law + damping) deterministically before collision detection.
        solve_joints_spring(dt);

        // Refresh bounds after spring forces (sleeping bodies may have woken, positions unchanged here).
        // Allocate temporary solver contact buffer in scratch, reserving alignment slack
        // (up to 64 bytes per allocation) so all arrays fit cleanly.
        constexpr usize kAlignSlack = 3u * kCacheLineSize;
        const usize remaining = scratch.remaining_bytes();
        const usize per_contact_bytes = sizeof(Contact3D) + sizeof(u32) + sizeof(f32);
        const usize usable = (remaining > kAlignSlack) ? (remaining - kAlignSlack) : 0u;
        const usize max_solver_cap_usize = usable / per_contact_bytes;
        const u32 solver_cap =
            max_solver_cap_usize > 4096u ? 4096u : static_cast<u32>(max_solver_cap_usize);
        Contact3D* solver_contacts =
            solver_cap > 0u ? scratch.alloc_array<Contact3D>(solver_cap) : nullptr;
        u32* solver_out_idx =
            solver_cap > 0u ? scratch.alloc_array<u32>(solver_cap) : nullptr;
        f32* solver_accum_jt =
            solver_cap > 0u ? scratch.alloc_array<f32>(solver_cap) : nullptr;
        if (!solver_contacts || !solver_out_idx || !solver_accum_jt) {
            solver_contacts = nullptr;
            solver_out_idx = nullptr;
            solver_accum_jt = nullptr;
        }
        u32 solver_count = 0u;
        u32 out_count = 0u;

        // Broad-phase + deterministic narrow-phase pair detection (id_a < id_b guaranteed).
        for (u32 i = 0u; i < n_active; ++i) {
            const u32 a = active_ids[i];
            const AABB3& ba = bounds[i];
            for (u32 j = i + 1u; j < n_active; ++j) {
                const u32 b = active_ids[j];
                if (is_static_[a] != 0u && is_static_[b] != 0u) {
                    continue;
                }
                const bool a_inactive = (is_static_[a] != 0u || sleeping_[a] != 0u);
                const bool b_inactive = (is_static_[b] != 0u || sleeping_[b] != 0u);
                if (a_inactive && b_inactive) {
                    continue;
                }
                if (((layer_mask_[a] & collide_mask_[b]) == 0u) ||
                    ((layer_mask_[b] & collide_mask_[a]) == 0u)) {
                    continue;
                }
                if (!ba.overlaps(bounds[j])) {
                    continue;
                }

                Vec3 normal{};
                Vec3 point{};
                f32 pen = 0.0f;
                if (!collide_bodies(a, b, normal, point, pen)) {
                    continue;
                }

                // Wake a sleeping dynamic body if contacted by a moving awake body.
                if (is_trigger_[a] == 0u && is_trigger_[b] == 0u) {
                    if (sleeping_[a] != 0u && is_static_[a] == 0u && is_static_[b] == 0u && sleeping_[b] == 0u) {
                        const f32 vb_sq = vel_x_[b] * vel_x_[b] + vel_y_[b] * vel_y_[b] + vel_z_[b] * vel_z_[b];
                        const f32 wb_sq = ang_vel_x_[b] * ang_vel_x_[b] + ang_vel_y_[b] * ang_vel_y_[b] + ang_vel_z_[b] * ang_vel_z_[b];
                        if (vb_sq > kSleepLinearVelSq || wb_sq > kSleepAngularVelSq) {
                            sleeping_[a] = 0u;
                            sleep_timer_[a] = 0.0f;
                        }
                    } else if (sleeping_[b] != 0u && is_static_[b] == 0u && is_static_[a] == 0u && sleeping_[a] == 0u) {
                        const f32 va_sq = vel_x_[a] * vel_x_[a] + vel_y_[a] * vel_y_[a] + vel_z_[a] * vel_z_[a];
                        const f32 wa_sq = ang_vel_x_[a] * ang_vel_x_[a] + ang_vel_y_[a] * ang_vel_y_[a] + ang_vel_z_[a] * ang_vel_z_[a];
                        if (va_sq > kSleepLinearVelSq || wa_sq > kSleepAngularVelSq) {
                            sleeping_[b] = 0u;
                            sleep_timer_[b] = 0.0f;
                        }
                    }
                }

                Contact3D c{};
                c.body_a = a;
                c.body_b = b;
                c.normal = normal;
                c.point = point;
                c.penetration = pen;
                c.impulse = 0.0f;

                u32 recorded_idx = kInvalidBody;
                if (out_contacts != nullptr && out_count < max_contacts) {
                    recorded_idx = out_count;
                    out_contacts[out_count++] = c;
                }

                if (is_trigger_[a] != 0u || is_trigger_[b] != 0u) {
                    if (last_step_contact_count_ < kMaxLastStepContacts) {
                        last_step_contacts_[last_step_contact_count_++] = c;
                    }
                    continue;
                }

                if (solver_contacts != nullptr && solver_out_idx != nullptr &&
                    solver_accum_jt != nullptr && solver_count < solver_cap) {
                    solver_contacts[solver_count] = c;
                    solver_out_idx[solver_count] = recorded_idx;
                    solver_accum_jt[solver_count] = 0.0f;
                    ++solver_count;
                } else {
                    f32 accum_jt = 0.0f;
                    resolve_velocity_contact(c, true, accum_jt);
                    resolve_position_contact(c);
                    if (recorded_idx != kInvalidBody && out_contacts != nullptr) {
                        out_contacts[recorded_idx].impulse = c.impulse;
                    }
                    if (last_step_contact_count_ < kMaxLastStepContacts) {
                        last_step_contacts_[last_step_contact_count_++] = c;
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
                resolve_velocity_contact(solver_contacts[k], apply_restitution, solver_accum_jt[k]);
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

        // Solve active distance joints (velocity projection + positional correction).
        constexpr u32 kDistanceJointIterations = 4u;
        for (u32 iter = 0u; iter < kDistanceJointIterations; ++iter) {
            solve_joints_distance(dt);
        }

        // Automatic deterministic sleeping for resting dynamic bodies.
        for (u32 i = 0u; i < n_active; ++i) {
            const u32 id = active_ids[i];
            if (is_static_[id] != 0u || inv_mass_[id] <= 0.0f || sleeping_[id] != 0u) {
                continue;
            }
            const f32 v_sq = vel_x_[id] * vel_x_[id] + vel_y_[id] * vel_y_[id] + vel_z_[id] * vel_z_[id];
            const f32 w_sq = ang_vel_x_[id] * ang_vel_x_[id] + ang_vel_y_[id] * ang_vel_y_[id] + ang_vel_z_[id] * ang_vel_z_[id];
            if (v_sq < kSleepLinearVelSq && w_sq < kSleepAngularVelSq) {
                sleep_timer_[id] += dt;
                if (sleep_timer_[id] >= kSleepTimeThreshold) {
                    sleeping_[id] = 1u;
                    vel_x_[id] = 0.0f;
                    vel_y_[id] = 0.0f;
                    vel_z_[id] = 0.0f;
                    ang_vel_x_[id] = 0.0f;
                    ang_vel_y_[id] = 0.0f;
                    ang_vel_z_[id] = 0.0f;
                }
            } else {
                sleep_timer_[id] = 0.0f;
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
        const Vec3 dir{dx, dy, dz};
        const f32 dir_len_sq = dir.length_sq();
        if (!std::isfinite(dir_len_sq) || dir_len_sq <= 1e-12f) {
            return 0u;
        }
        const Vec3 d = dir * (1.0f / std::sqrt(dir_len_sq));

        u32 count = 0u;
        for (u32 id = 0u; id < high_water_; ++id) {
            if (active_[id] == 0u || is_trigger_[id] != 0u) {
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
                    hit = ray_vs_sphere(origin, d, max_dist, Sphere{p, radius_[id]}, t, n);
                    break;
                case ShapeType::Capsule:
                    hit = ray_vs_capsule(origin, d, max_dist, Capsule{p, radius_[id], height_[id]}, t, n);
                    break;
                case ShapeType::AABB:
                default:
                    if (is_rotated(id)) {
                        hit = ray_vs_obb(origin, d, max_dist, make_obb(id), t, n);
                    } else {
                        hit = ray_vs_aabb(
                            origin, d, max_dist, AABB3::from_center_extents(p, {hx_[id], hy_[id], hz_[id]}), t, n);
                    }
                    break;
            }

            if (!hit || t < 0.0f || t > max_dist) {
                continue;
            }

            RaycastHit3D entry{};
            entry.body = id;
            entry.point = origin + d * t;
            entry.normal = n;
            entry.distance = t;
            entry.hit = true;

            // Deterministic insertion sort by ascending distance, tie-break by ascending body ID.
            auto is_before = [](const RaycastHit3D& a, const RaycastHit3D& b) noexcept -> bool {
                if (a.distance != b.distance) {
                    return a.distance < b.distance;
                }
                return a.body < b.body;
            };

            if (count < max_hits) {
                u32 pos = count++;
                while (pos > 0u && is_before(entry, out_hits[pos - 1u])) {
                    out_hits[pos] = out_hits[pos - 1u];
                    --pos;
                }
                out_hits[pos] = entry;
            } else if (is_before(entry, out_hits[max_hits - 1u])) {
                u32 pos = max_hits - 1u;
                while (pos > 0u && is_before(entry, out_hits[pos - 1u])) {
                    out_hits[pos] = out_hits[pos - 1u];
                    --pos;
                }
                out_hits[pos] = entry;
            }
        }

        return count;
    }

    SphereCastHit3D sphere_cast(f32 ox, f32 oy, f32 oz,
                                f32 dx, f32 dy, f32 dz,
                                f32 radius,
                                f32 max_dist,
                                u32 layer_mask = 0xFFFFFFFFu) const noexcept {
        SphereCastHit3D best{};
        if (capacity_ == 0u ||
            !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
            !std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz) ||
            !std::isfinite(radius) || radius < 0.0f ||
            !std::isfinite(max_dist) || max_dist < 0.0f) {
            return best;
        }
        const Vec3 origin{ox, oy, oz};
        const Vec3 dir{dx, dy, dz};
        const f32 dir_len_sq = dir.length_sq();
        if (!std::isfinite(dir_len_sq) || dir_len_sq <= 1e-12f) {
            return best;
        }
        const Vec3 d = dir * (1.0f / std::sqrt(dir_len_sq));
        f32 best_t = max_dist;

        for (u32 id = 0u; id < high_water_; ++id) {
            if (active_[id] == 0u || is_trigger_[id] != 0u) {
                continue;
            }
            if ((layer_mask_[id] & layer_mask) == 0u) {
                continue;
            }

            f32 t = 0.0f;
            Vec3 n{};
            Vec3 impact_pt{};
            bool hit = false;
            const Vec3 p{pos_x_[id], pos_y_[id], pos_z_[id]};
            switch (static_cast<ShapeType>(shape_[id])) {
                case ShapeType::Sphere: {
                    const Sphere expanded{p, radius_[id] + radius};
                    if (ray_vs_sphere(origin, d, best_t, expanded, t, n)) {
                        hit = true;
                        impact_pt = p + n * radius_[id];
                    }
                    break;
                }
                case ShapeType::Capsule: {
                    const AABB3 b = Capsule{p, radius_[id], height_[id]}.bounds();
                    const AABB3 expanded{
                        {b.min.x - radius, b.min.y - radius, b.min.z - radius},
                        {b.max.x + radius, b.max.y + radius, b.max.z + radius},
                    };
                    if (ray_vs_aabb(origin, d, best_t, expanded, t, n)) {
                        hit = true;
                        const Vec3 sweep_pos = origin + d * t;
                        impact_pt = {
                            clamp_f32(sweep_pos.x, b.min.x, b.max.x),
                            clamp_f32(sweep_pos.y, b.min.y, b.max.y),
                            clamp_f32(sweep_pos.z, b.min.z, b.max.z),
                        };
                    }
                    break;
                }
                case ShapeType::AABB:
                default: {
                    if (is_rotated(id)) {
                        OBB3DData obb = make_obb(id);
                        OBB3DData expanded = obb;
                        expanded.half_extents[0] += radius;
                        expanded.half_extents[1] += radius;
                        expanded.half_extents[2] += radius;
                        if (ray_vs_obb(origin, d, best_t, expanded, t, n)) {
                            hit = true;
                            const Vec3 sweep_pos = origin + d * t;
                            const Vec3 rel = sweep_pos - obb.center;
                            impact_pt = obb.center;
                            for (u32 ax = 0u; ax < 3u; ++ax) {
                                const f32 proj = clamp_f32(rel.dot(obb.axes[ax]), -obb.half_extents[ax], obb.half_extents[ax]);
                                impact_pt += obb.axes[ax] * proj;
                            }
                        }
                    } else {
                        const AABB3 b = AABB3::from_center_extents(p, {hx_[id], hy_[id], hz_[id]});
                        const AABB3 expanded{
                            {b.min.x - radius, b.min.y - radius, b.min.z - radius},
                            {b.max.x + radius, b.max.y + radius, b.max.z + radius},
                        };
                        if (ray_vs_aabb(origin, d, best_t, expanded, t, n)) {
                            hit = true;
                            const Vec3 sweep_pos = origin + d * t;
                            impact_pt = {
                                clamp_f32(sweep_pos.x, b.min.x, b.max.x),
                                clamp_f32(sweep_pos.y, b.min.y, b.max.y),
                                clamp_f32(sweep_pos.z, b.min.z, b.max.z),
                            };
                        }
                    }
                    break;
                }
            }

            if (hit && t >= 0.0f && t <= best_t && (!best.hit || t < best_t)) {
                best.hit = true;
                best.body_id = id;
                best.distance = t;
                best.hx = impact_pt.x;
                best.hy = impact_pt.y;
                best.hz = impact_pt.z;
                best.nx = n.x;
                best.ny = n.y;
                best.nz = n.z;
                best_t = t;
            }
        }

        return best;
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
        Vec3 vel = wish_vel;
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

                    // Optional stair step-up when hitting a steep obstacle while grounded.
                    if (step_height > 0.0f && n.y < max_slope_cos && (started_grounded || grounded)) {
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

    bool probe_ground(u32 body_id, Vec3 pos, f32 max_slope_cos, Vec3& out_normal) noexcept {
        constexpr f32 kProbeDist = 0.02f;
        const Vec3 probe_pos{pos.x, pos.y - kProbeDist, pos.z};
        set_position(body_id, probe_pos);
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
        set_position(body_id, pos);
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

    // Narrow-phase: normal points from `a` toward `b`.
    bool collide_bodies(u32 a, u32 b, Vec3& out_normal, Vec3& out_point, f32& out_pen) const noexcept {
        const ShapeType sa = static_cast<ShapeType>(shape_[a]);
        const ShapeType sb = static_cast<ShapeType>(shape_[b]);
        const Vec3 pa{pos_x_[a], pos_y_[a], pos_z_[a]};
        const Vec3 pb{pos_x_[b], pos_y_[b], pos_z_[b]};

        if (sa == ShapeType::AABB && sb == ShapeType::AABB) {
            if (is_rotated(a) || is_rotated(b)) {
                return collide_obb_obb(make_obb(a), make_obb(b), out_normal, out_point, out_pen);
            }
            return collide_aabb_aabb(
                AABB3::from_center_extents(pa, {hx_[a], hy_[a], hz_[a]}),
                AABB3::from_center_extents(pb, {hx_[b], hy_[b], hz_[b]}),
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::Sphere && sb == ShapeType::Sphere) {
            return collide_sphere_sphere(
                Sphere{pa, radius_[a]}, Sphere{pb, radius_[b]},
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::Sphere && sb == ShapeType::AABB) {
            if (is_rotated(b)) {
                return collide_sphere_obb(Sphere{pa, radius_[a]}, make_obb(b), out_normal, out_point, out_pen);
            }
            return collide_sphere_aabb(
                Sphere{pa, radius_[a]},
                AABB3::from_center_extents(pb, {hx_[b], hy_[b], hz_[b]}),
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::AABB && sb == ShapeType::Sphere) {
            const bool hit = is_rotated(a)
                ? collide_sphere_obb(Sphere{pb, radius_[b]}, make_obb(a), out_normal, out_point, out_pen)
                : collide_sphere_aabb(
                      Sphere{pb, radius_[b]},
                      AABB3::from_center_extents(pa, {hx_[a], hy_[a], hz_[a]}),
                      out_normal, out_point, out_pen);
            if (!hit) {
                return false;
            }
            out_normal = -out_normal;
            return true;
        }
        if (sa == ShapeType::Capsule && sb == ShapeType::Sphere) {
            return collide_capsule_sphere(
                Capsule{pa, radius_[a], height_[a]}, Sphere{pb, radius_[b]},
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::Sphere && sb == ShapeType::Capsule) {
            if (!collide_capsule_sphere(
                    Capsule{pb, radius_[b], height_[b]}, Sphere{pa, radius_[a]},
                    out_normal, out_point, out_pen)) {
                return false;
            }
            out_normal = -out_normal;
            return true;
        }
        if (sa == ShapeType::Capsule && sb == ShapeType::Capsule) {
            return collide_capsule_capsule(
                Capsule{pa, radius_[a], height_[a]}, Capsule{pb, radius_[b], height_[b]},
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::Capsule && sb == ShapeType::AABB) {
            return collide_capsule_aabb(
                Capsule{pa, radius_[a], height_[a]},
                AABB3::from_center_extents(pb, {hx_[b], hy_[b], hz_[b]}),
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::AABB && sb == ShapeType::Capsule) {
            if (!collide_capsule_aabb(
                    Capsule{pb, radius_[b], height_[b]},
                    AABB3::from_center_extents(pa, {hx_[a], hy_[a], hz_[a]}),
                    out_normal, out_point, out_pen)) {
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

    // Full 15-axis SAT OBB-vs-OBB narrow-phase. Normal points from `a` toward `b`.
    static bool collide_obb_obb(const OBB3DData& a,
                                const OBB3DData& b,
                                Vec3& out_normal,
                                Vec3& out_point,
                                f32& out_pen) noexcept {
        constexpr f32 kSatEps = 1e-6f;
        const f32* ea = a.half_extents;
        const f32* eb = b.half_extents;

        f32 r[3][3]{};
        f32 abs_r[3][3]{};
        for (i32 i = 0; i < 3; ++i) {
            for (i32 j = 0; j < 3; ++j) {
                r[i][j] = a.axes[i].dot(b.axes[j]);
                abs_r[i][j] = std::fabs(r[i][j]) + kSatEps;
            }
        }

        const Vec3 t_world = b.center - a.center;
        const f32 t[3] = {
            t_world.dot(a.axes[0]),
            t_world.dot(a.axes[1]),
            t_world.dot(a.axes[2]),
        };

        f32 min_overlap = 1e30f;
        Vec3 best_axis{};
        bool best_valid = false;

        auto test_axis = [&](Vec3 axis_world, f32 ra, f32 rb, f32 dist_signed) noexcept -> bool {
            const f32 len_sq = axis_world.length_sq();
            if (len_sq <= 1e-10f) {
                return true;
            }
            const f32 overlap = (ra + rb) - std::fabs(dist_signed);
            if (overlap <= 0.0f) {
                return false;
            }
            const f32 inv_len = 1.0f / std::sqrt(len_sq);
            const f32 world_overlap = overlap * inv_len;
            if (!best_valid || world_overlap < min_overlap) {
                min_overlap = world_overlap;
                Vec3 n = axis_world * inv_len;
                // Orient normal from A toward B (same direction as t_world = b.center - a.center).
                if (n.dot(t_world) < 0.0f) {
                    n = -n;
                }
                best_axis = n;
                best_valid = true;
            }
            return true;
        };

        // 1. Axes of A
        for (i32 i = 0; i < 3; ++i) {
            const f32 ra = ea[i];
            const f32 rb = eb[0] * abs_r[i][0] + eb[1] * abs_r[i][1] + eb[2] * abs_r[i][2];
            if (!test_axis(a.axes[i], ra, rb, t[i])) {
                return false;
            }
        }

        // 2. Axes of B
        for (i32 j = 0; j < 3; ++j) {
            const f32 ra = ea[0] * abs_r[0][j] + ea[1] * abs_r[1][j] + ea[2] * abs_r[2][j];
            const f32 rb = eb[j];
            const f32 dist = t[0] * r[0][j] + t[1] * r[1][j] + t[2] * r[2][j];
            if (!test_axis(b.axes[j], ra, rb, dist)) {
                return false;
            }
        }

        // 3. Cross-product axes Ai x Bj
        for (i32 i = 0; i < 3; ++i) {
            const i32 i1 = (i + 1) % 3;
            const i32 i2 = (i + 2) % 3;
            for (i32 j = 0; j < 3; ++j) {
                const i32 j1 = (j + 1) % 3;
                const i32 j2 = (j + 2) % 3;
                const Vec3 cross_axis = a.axes[i].cross(b.axes[j]);
                if (cross_axis.length_sq() <= 1e-8f) {
                    continue;
                }
                const f32 ra = ea[i1] * abs_r[i2][j] + ea[i2] * abs_r[i1][j];
                const f32 rb = eb[j1] * abs_r[i][j2] + eb[j2] * abs_r[i][j1];
                const f32 dist = t[i2] * r[i1][j] - t[i1] * r[i2][j];
                if (!test_axis(cross_axis, ra, rb, dist)) {
                    return false;
                }
            }
        }

        if (!best_valid) {
            return false;
        }

        auto support_point = [](const OBB3DData& box, Vec3 dir) noexcept -> Vec3 {
            Vec3 p = box.center;
            for (i32 i = 0; i < 3; ++i) {
                const f32 s = (dir.dot(box.axes[i]) >= 0.0f) ? 1.0f : -1.0f;
                p += box.axes[i] * (s * box.half_extents[i]);
            }
            return p;
        };

        out_normal = best_axis;
        out_pen = min_overlap;
        const Vec3 sup_a = support_point(a, best_axis);
        const Vec3 sup_b = support_point(b, -best_axis);
        out_point = (sup_a + sup_b) * 0.5f;
        return true;
    }

    // Normal points from sphere `s` toward OBB `obb`.
    static bool collide_sphere_obb(const Sphere& s,
                                   const OBB3DData& obb,
                                   Vec3& out_normal,
                                   Vec3& out_point,
                                   f32& out_pen) noexcept {
        const Vec3 rel = s.center - obb.center;
        Vec3 closest = obb.center;
        f32 local_d[3]{};
        bool inside = true;

        for (i32 i = 0; i < 3; ++i) {
            const f32 dist = rel.dot(obb.axes[i]);
            local_d[i] = dist;
            if (dist > obb.half_extents[i]) {
                closest += obb.axes[i] * obb.half_extents[i];
                inside = false;
            } else if (dist < -obb.half_extents[i]) {
                closest -= obb.axes[i] * obb.half_extents[i];
                inside = false;
            } else {
                closest += obb.axes[i] * dist;
            }
        }

        if (!inside) {
            const Vec3 d = closest - s.center;
            const f32 dist_sq = d.length_sq();
            if (dist_sq >= s.radius * s.radius) {
                return false;
            }
            const f32 dist = std::sqrt(dist_sq);
            out_normal = (dist > 1e-6f) ? (d * (1.0f / dist)) : -obb.axes[1];
            out_pen = s.radius - dist;
            out_point = closest;
            return true;
        }

        // Sphere center is inside OBB: normal points from sphere toward box (opposite of exit face).
        f32 min_d = 1e30f;
        i32 best_axis = 0;
        f32 best_sign = 1.0f;
        for (i32 i = 0; i < 3; ++i) {
            const f32 d_pos = obb.half_extents[i] - local_d[i];
            if (d_pos < min_d) {
                min_d = d_pos;
                best_axis = i;
                best_sign = -1.0f;
            }
            const f32 d_neg = obb.half_extents[i] + local_d[i];
            if (d_neg < min_d) {
                min_d = d_neg;
                best_axis = i;
                best_sign = 1.0f;
            }
        }

        out_normal = obb.axes[best_axis] * best_sign;
        out_pen = s.radius + min_d;
        out_point = s.center;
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

    Vec3 inv_inertia_mul(u32 id, Vec3 v) const noexcept {
        if (is_static_[id] != 0u || inv_mass_[id] <= 0.0f) {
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

    void resolve_velocity_contact(Contact3D& c, bool apply_restitution, f32& accum_jt) noexcept {
        const u32 a = c.body_a;
        const u32 b = c.body_b;
        const f32 ima = (sleeping_[a] != 0u) ? 0.0f : inv_mass_[a];
        const f32 imb = (sleeping_[b] != 0u) ? 0.0f : inv_mass_[b];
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

        // Coulomb friction impulse clamped to total accumulated normal impulse.
        const Vec3 wa2{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
        const Vec3 wb2{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
        const Vec3 va_after = Vec3{vel_x_[a], vel_y_[a], vel_z_[a]} + wa2.cross(ra);
        const Vec3 vb_after = Vec3{vel_x_[b], vel_y_[b], vel_z_[b]} + wb2.cross(rb);
        const Vec3 rv_after = vb_after - va_after;
        const Vec3 tangent = rv_after - c.normal * rv_after.dot(c.normal);
        const f32 t_len_sq = tangent.length_sq();
        if (t_len_sq > 1e-12f) {
            const Vec3 t_dir = tangent * (1.0f / std::sqrt(t_len_sq));
            const Vec3 ang_ta = (sleeping_[a] != 0u) ? Vec3{} : inv_inertia_mul(a, ra.cross(t_dir)).cross(ra);
            const Vec3 ang_tb = (sleeping_[b] != 0u) ? Vec3{} : inv_inertia_mul(b, rb.cross(t_dir)).cross(rb);
            const f32 denom_t = im_sum + t_dir.dot(ang_ta + ang_tb);
            if (denom_t > 1e-12f) {
                const f32 mu = std::sqrt(friction_[a] * friction_[b]);
                const f32 max_jt = c.impulse * mu;
                const f32 djt = -rv_after.dot(t_dir) / denom_t;
                const f32 new_jt = clamp_f32(accum_jt + djt, -max_jt, max_jt);
                const f32 applied_jt = new_jt - accum_jt;
                accum_jt = new_jt;

                const Vec3 imp_t = t_dir * applied_jt;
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
        }
    }

    void resolve_position_contact(const Contact3D& c) noexcept {
        const u32 a = c.body_a;
        const u32 b = c.body_b;
        const f32 ima = (sleeping_[a] != 0u) ? 0.0f : inv_mass_[a];
        const f32 imb = (sleeping_[b] != 0u) ? 0.0f : inv_mass_[b];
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
            const Joint3D& j = joints_[i];
            if (j.active == 0u || j.kind != 1u) {
                continue;
            }
            const u32 a = j.body_a;
            const u32 b = j.body_b;
            if (!is_active(a) || !is_active(b)) {
                continue;
            }
            const bool a_dyn = (is_static_[a] == 0u && inv_mass_[a] > 0.0f);
            const bool b_dyn = (is_static_[b] == 0u && inv_mass_[b] > 0.0f);
            if (!a_dyn && !b_dyn) {
                continue;
            }

            const Quat qa{rot_x_[a], rot_y_[a], rot_z_[a], rot_w_[a]};
            const Quat qb{rot_x_[b], rot_y_[b], rot_z_[b], rot_w_[b]};
            const Vec3 ra = qa.rotate_vec({j.anchor_a[0], j.anchor_a[1], j.anchor_a[2]});
            const Vec3 rb = qb.rotate_vec({j.anchor_b[0], j.anchor_b[1], j.anchor_b[2]});
            const Vec3 pa{pos_x_[a] + ra.x, pos_y_[a] + ra.y, pos_z_[a] + ra.z};
            const Vec3 pb{pos_x_[b] + rb.x, pos_y_[b] + rb.y, pos_z_[b] + rb.z};
            const Vec3 delta = pb - pa;
            const f32 dist = delta.length();
            if (dist <= 1e-6f) {
                continue;
            }
            const Vec3 axis = delta * (1.0f / dist);

            const Vec3 wa{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
            const Vec3 wb{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
            const Vec3 va = Vec3{vel_x_[a], vel_y_[a], vel_z_[a]} + wa.cross(ra);
            const Vec3 vb = Vec3{vel_x_[b], vel_y_[b], vel_z_[b]} + wb.cross(rb);
            const f32 rel_v = (vb - va).dot(axis);
            const f32 stretch = dist - j.rest_length;
            const f32 force = j.stiffness * stretch + j.damping * rel_v;
            const f32 imp_mag = force * dt;
            if (std::fabs(imp_mag) <= 1e-8f) {
                continue;
            }

            const Vec3 imp = axis * imp_mag;
            if (a_dyn) {
                apply_impulse_at_point(a, imp, pa);
            }
            if (b_dyn) {
                apply_impulse_at_point(b, -imp, pb);
            }
        }
    }

    void solve_joints_distance(f32 dt) noexcept {
        for (u32 i = 0u; i < kMaxJoints; ++i) {
            const Joint3D& j = joints_[i];
            if (j.active == 0u || j.kind != 0u) {
                continue;
            }
            const u32 a = j.body_a;
            const u32 b = j.body_b;
            if (!is_active(a) || !is_active(b)) {
                continue;
            }
            const bool a_dyn = (is_static_[a] == 0u && inv_mass_[a] > 0.0f);
            const bool b_dyn = (is_static_[b] == 0u && inv_mass_[b] > 0.0f);
            if (!a_dyn && !b_dyn) {
                continue;
            }

            const Quat qa{rot_x_[a], rot_y_[a], rot_z_[a], rot_w_[a]};
            const Quat qb{rot_x_[b], rot_y_[b], rot_z_[b], rot_w_[b]};
            const Vec3 ra = qa.rotate_vec({j.anchor_a[0], j.anchor_a[1], j.anchor_a[2]});
            const Vec3 rb = qb.rotate_vec({j.anchor_b[0], j.anchor_b[1], j.anchor_b[2]});
            const Vec3 pa{pos_x_[a] + ra.x, pos_y_[a] + ra.y, pos_z_[a] + ra.z};
            const Vec3 pb{pos_x_[b] + rb.x, pos_y_[b] + rb.y, pos_z_[b] + rb.z};
            const Vec3 delta = pb - pa;
            const f32 dist = delta.length();
            if (dist <= 1e-6f) {
                continue;
            }
            const Vec3 axis = delta * (1.0f / dist);
            const f32 err = dist - j.rest_length;

            if (std::fabs(err) > 1e-4f) {
                if (a_dyn) {
                    sleeping_[a] = 0u;
                    sleep_timer_[a] = 0.0f;
                }
                if (b_dyn) {
                    sleeping_[b] = 0u;
                    sleep_timer_[b] = 0.0f;
                }
            }

            const f32 ima = a_dyn ? inv_mass_[a] : 0.0f;
            const f32 imb = b_dyn ? inv_mass_[b] : 0.0f;
            const f32 im_sum = ima + imb;
            if (im_sum <= 0.0f) {
                continue;
            }

            const Vec3 ang_term_a = a_dyn ? inv_inertia_mul(a, ra.cross(axis)).cross(ra) : Vec3{};
            const Vec3 ang_term_b = b_dyn ? inv_inertia_mul(b, rb.cross(axis)).cross(rb) : Vec3{};
            const f32 eff_mass_inv = im_sum + axis.dot(ang_term_a + ang_term_b);
            if (eff_mass_inv <= 1e-12f) {
                continue;
            }

            // Velocity constraint with Baumgarte bias + optional damping.
            const Vec3 wa{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
            const Vec3 wb{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
            const Vec3 va = Vec3{vel_x_[a], vel_y_[a], vel_z_[a]} + wa.cross(ra);
            const Vec3 vb = Vec3{vel_x_[b], vel_y_[b], vel_z_[b]} + wb.cross(rb);
            const f32 rel_v = (vb - va).dot(axis);
            const f32 baumgarte = (j.stiffness > 0.0f) ? clamp_f32(j.stiffness, 0.0f, 1.0f) : 0.25f;
            const f32 bias = (dt > 1e-6f) ? (baumgarte * err / dt) : 0.0f;
            const f32 imp_mag = (rel_v + bias) / eff_mass_inv;
            const Vec3 imp = axis * imp_mag;
            if (a_dyn) {
                apply_impulse_at_point(a, imp, pa);
            }
            if (b_dyn) {
                apply_impulse_at_point(b, -imp, pb);
            }

            // Direct positional correction for tight distance locking.
            if (std::fabs(err) > 1e-4f) {
                constexpr f32 kPosPercent = 0.5f;
                const f32 corr_mag = (err * kPosPercent) / im_sum;
                const Vec3 corr = axis * corr_mag;
                if (a_dyn) {
                    pos_x_[a] += corr.x * ima;
                    pos_y_[a] += corr.y * ima;
                    pos_z_[a] += corr.z * ima;
                }
                if (b_dyn) {
                    pos_x_[b] -= corr.x * imb;
                    pos_y_[b] -= corr.y * imb;
                    pos_z_[b] -= corr.z * imb;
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
    u8* sleeping_ = nullptr;
    f32* sleep_timer_ = nullptr;
    u8* active_ = nullptr;
    u32* free_list_ = nullptr;
    u32* generation_ = nullptr;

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
