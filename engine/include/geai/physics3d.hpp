#pragma once

#include "geai/memory.hpp"
#include "geai/physics_advanced.hpp"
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

// ============================================================================
// Deterministic 3D Physics World (Zero Heap Allocations, SoA in LinearArena)
// ============================================================================

class PhysicsWorld3D {
public:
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
            !inv_inertia_x_ || !inv_inertia_y_ || !inv_inertia_z_ ||
            !hx_ || !hy_ || !hz_ || !radius_ || !height_ || !inv_mass_ ||
            !restitution_ || !friction_ || !layer_mask_ || !collide_mask_ ||
            !shape_ || !is_static_ || !is_trigger_ || !sleeping_ || !sleep_timer_ ||
            !active_ || !free_list_ || !generation_) {
            capacity_ = 0u;
            high_water_ = 0u;
            active_count_ = 0u;
            free_count_ = 0u;
            return false;
        }

        std::memset(active_, 0, n);
        std::memset(sleeping_, 0, n);
        std::memset(sleep_timer_, 0, n * sizeof(f32));
        std::memset(generation_, 0, n * sizeof(u32));
        capacity_ = max_bodies;
        high_water_ = 0u;
        active_count_ = 0u;
        free_count_ = 0u;
        return true;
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
            const f32 r2 = radius_[id] * radius_[id];
            const f32 inv_i = (r2 > 1e-6f) ? (2.5f * inv_mass_[id] / r2) : 0.0f;
            inv_inertia_x_[id] = inv_i;
            inv_inertia_y_[id] = inv_i;
            inv_inertia_z_[id] = inv_i;
        } else if (desc.shape == ShapeType::Capsule) {
            const f32 r = radius_[id];
            const f32 h = height_[id] > r * 2.0f ? height_[id] : r * 2.0f;
            const f32 dy = (3.0f * r * r + h * h);
            const f32 dxz = 6.0f * r * r;
            inv_inertia_x_[id] = (dy > 1e-6f) ? (12.0f * inv_mass_[id] / dy) : 0.0f;
            inv_inertia_y_[id] = (dxz > 1e-6f) ? (12.0f * inv_mass_[id] / dxz) : 0.0f;
            inv_inertia_z_[id] = inv_inertia_x_[id];
        } else {
            const f32 x2 = hx_[id] * hx_[id];
            const f32 y2 = hy_[id] * hy_[id];
            const f32 z2 = hz_[id] * hz_[id];
            inv_inertia_x_[id] = ((y2 + z2) > 1e-6f) ? (3.0f * inv_mass_[id] / (y2 + z2)) : 0.0f;
            inv_inertia_y_[id] = ((x2 + z2) > 1e-6f) ? (3.0f * inv_mass_[id] / (x2 + z2)) : 0.0f;
            inv_inertia_z_[id] = ((x2 + y2) > 1e-6f) ? (3.0f * inv_mass_[id] / (x2 + y2)) : 0.0f;
        }
        restitution_[id] = std::isfinite(desc.restitution) ? clamp_f32(desc.restitution, 0.0f, 1.0f) : 0.0f;
        friction_[id] = (std::isfinite(desc.friction) && desc.friction > 0.0f) ? desc.friction : 0.0f;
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
        wake_overlapping_sleepers(body_aabb(id), id);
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
        if (is_static_[id] == 0u) {
            wake_body(id);
        }
    }

    void set_velocity(u32 id, Vec3 v) noexcept {
        if (!is_active(id)) {
            return;
        }
        wake_overlapping_sleepers(body_aabb(id), id);
        vel_x_[id] = v.x;
        vel_y_[id] = v.y;
        vel_z_[id] = v.z;
        if (is_static_[id] == 0u) {
            wake_body(id);
        }
    }

    Quat rotation(u32 id) const noexcept {
        if (!is_active(id)) {
            return Quat::identity();
        }
        return {rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
    }

    void set_rotation(u32 id, Quat q) noexcept {
        if (!is_active(id)) {
            return;
        }
        const Quat nq = q.normalized();
        rot_x_[id] = nq.x;
        rot_y_[id] = nq.y;
        rot_z_[id] = nq.z;
        rot_w_[id] = nq.w;
        if (is_static_[id] == 0u) {
            wake_body(id);
        }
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
        if (is_static_[id] == 0u) {
            wake_body(id);
        }
    }

    bool is_sleeping(u32 id) const noexcept {
        return is_active(id) && sleeping_[id] != 0u;
    }

    void wake_body(u32 id) noexcept {
        if (!is_active(id) || is_static_[id] != 0u) {
            return;
        }
        sleeping_[id] = 0u;
        sleep_timer_[id] = 0.0f;
    }

    bool apply_impulse_at_point(u32 id, Vec3 impulse, Vec3 world_point) noexcept {
        if (!is_active(id) || is_static_[id] != 0u || inv_mass_[id] <= 0.0f) {
            return false;
        }
        if (!std::isfinite(impulse.x) || !std::isfinite(impulse.y) || !std::isfinite(impulse.z) ||
            !std::isfinite(world_point.x) || !std::isfinite(world_point.y) || !std::isfinite(world_point.z)) {
            return false;
        }
        wake_body(id);
        const f32 im = inv_mass_[id];
        vel_x_[id] += impulse.x * im;
        vel_y_[id] += impulse.y * im;
        vel_z_[id] += impulse.z * im;
        const Vec3 r{world_point.x - pos_x_[id], world_point.y - pos_y_[id], world_point.z - pos_z_[id]};
        const Vec3 torque_imp = r.cross(impulse);
        const Vec3 dw = apply_inv_inertia_world(id, torque_imp);
        ang_vel_x_[id] += dw.x;
        ang_vel_y_[id] += dw.y;
        ang_vel_z_[id] += dw.z;
        return true;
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
            default:
                if (std::fabs(rot_w_[id]) < 0.99999f) {
                    const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
                    const Vec3 ax = q.rotate_vec({1.0f, 0.0f, 0.0f});
                    const Vec3 ay = q.rotate_vec({0.0f, 1.0f, 0.0f});
                    const Vec3 az = q.rotate_vec({0.0f, 0.0f, 1.0f});
                    const Vec3 ext{
                        std::fabs(ax.x) * hx_[id] + std::fabs(ay.x) * hy_[id] + std::fabs(az.x) * hz_[id],
                        std::fabs(ax.y) * hx_[id] + std::fabs(ay.y) * hy_[id] + std::fabs(az.y) * hz_[id],
                        std::fabs(ax.z) * hx_[id] + std::fabs(ay.z) * hy_[id] + std::fabs(az.z) * hz_[id],
                    };
                    return AABB3::from_center_extents(p, ext);
                }
                return AABB3::from_center_extents(p, {hx_[id], hy_[id], hz_[id]});
        }
    }

    u32 step(memory::FrameStackAllocator& scratch,
             f32 dt,
             Vec3 gravity,
             Contact3D* out_contacts,
             u32 max_contacts) noexcept {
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
        const f32 lin_damp = 1.0f / (1.0f + 0.08f * dt);
        const f32 ang_damp = 1.0f / (1.0f + 1.25f * dt);
        u32 n_active = 0u;
        for (u32 id = 0u; id < high_water_; ++id) {
            if (active_[id] == 0u) {
                continue;
            }
            if (is_static_[id] == 0u && inv_mass_[id] > 0.0f && sleeping_[id] == 0u) {
                const Vec3 prev_pos{pos_x_[id], pos_y_[id], pos_z_[id]};
                vel_x_[id] = (vel_x_[id] + gravity.x * dt) * lin_damp;
                vel_y_[id] = (vel_y_[id] + gravity.y * dt) * lin_damp;
                vel_z_[id] = (vel_z_[id] + gravity.z * dt) * lin_damp;
                pos_x_[id] += vel_x_[id] * dt;
                pos_y_[id] += vel_y_[id] * dt;
                pos_z_[id] += vel_z_[id] * dt;

                // Swept-sphere CCD to prevent fast projectiles from tunneling through thin walls.
                if (static_cast<ShapeType>(shape_[id]) == ShapeType::Sphere && is_trigger_[id] == 0u) {
                    const Vec3 disp{
                        pos_x_[id] - prev_pos.x,
                        pos_y_[id] - prev_pos.y,
                        pos_z_[id] - prev_pos.z
                    };
                    const f32 disp_len = std::sqrt(disp.length_sq());
                    const f32 r = radius_[id];
                    if (disp_len > r * 0.5f && disp_len > 1e-5f) {
                        const Vec3 dir = disp * (1.0f / disp_len);
                        const RaycastHit3D hit = raycast_ccd_solid(id, prev_pos, dir, disp_len + r);
                        if (hit.hit && hit.distance < disp_len + r) {
                            const f32 safe_t = (hit.distance > r * 0.45f) ? (hit.distance - r * 0.45f) : 0.0f;
                            pos_x_[id] = prev_pos.x + dir.x * safe_t;
                            pos_y_[id] = prev_pos.y + dir.y * safe_t;
                            pos_z_[id] = prev_pos.z + dir.z * safe_t;
                        }
                    }
                }

                ang_vel_x_[id] *= ang_damp;
                ang_vel_y_[id] *= ang_damp;
                ang_vel_z_[id] *= ang_damp;
                const f32 wx = ang_vel_x_[id];
                const f32 wy = ang_vel_y_[id];
                const f32 wz = ang_vel_z_[id];
                if (wx * wx + wy * wy + wz * wz > 1e-10f) {
                    const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
                    const Quat dq = Quat::multiply({wx, wy, wz, 0.0f}, q);
                    const f32 hdt = 0.5f * dt;
                    const Quat qn = Quat{
                        q.x + dq.x * hdt,
                        q.y + dq.y * hdt,
                        q.z + dq.z * hdt,
                        q.w + dq.w * hdt,
                    }.normalized();
                    rot_x_[id] = qn.x;
                    rot_y_[id] = qn.y;
                    rot_z_[id] = qn.z;
                    rot_w_[id] = qn.w;
                }
            }
            active_ids[n_active] = id;
            bounds[n_active] = body_aabb(id);
            ++n_active;
        }

        // Allocate temporary solver contact buffer in scratch, reserving alignment slack
        // (up to 64 bytes per allocation) so all arrays fit cleanly.
        constexpr usize kAlignSlack = 5u * kCacheLineSize;
        const usize remaining = scratch.remaining_bytes();
        const usize per_contact_bytes = sizeof(Contact3D) + sizeof(u32) + 2u * sizeof(f32) + sizeof(u8);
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
        u8* solver_pos_primary =
            solver_cap > 0u ? scratch.alloc_array<u8>(solver_cap) : nullptr;
        if (!solver_contacts || !solver_out_idx || !solver_accum_jt1 || !solver_accum_jt2 || !solver_pos_primary) {
            solver_contacts = nullptr;
            solver_out_idx = nullptr;
            solver_accum_jt1 = nullptr;
            solver_accum_jt2 = nullptr;
            solver_pos_primary = nullptr;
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
                const bool a_asleep = (is_static_[a] != 0u || sleeping_[a] != 0u);
                const bool b_asleep = (is_static_[b] != 0u || sleeping_[b] != 0u);
                if (a_asleep && b_asleep) {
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
                Vec3 points[4]{};
                f32 pens[4]{};
                const u32 n_pts = collide_bodies_manifold(a, b, normal, points, pens, 4u);
                if (n_pts == 0u) {
                    continue;
                }

                u32 deepest_k = 0u;
                f32 max_pen = pens[0];
                for (u32 k = 1u; k < n_pts; ++k) {
                    if (pens[k] > max_pen) {
                        max_pen = pens[k];
                        deepest_k = k;
                    }
                }

                if (is_trigger_[a] == 0u && is_trigger_[b] == 0u) {
                    const Vec3 rv{vel_x_[b] - vel_x_[a], vel_y_[b] - vel_y_[a], vel_z_[b] - vel_z_[a]};
                    if (max_pen > 0.02f || rv.length_sq() > 0.04f) {
                        if (is_static_[a] == 0u && sleeping_[a] != 0u) wake_body(a);
                        if (is_static_[b] == 0u && sleeping_[b] != 0u) wake_body(b);
                    }
                }

                // Emit one summary Contact3D per colliding pair for backwards-compatible callers.
                Contact3D summary{};
                summary.body_a = a;
                summary.body_b = b;
                summary.normal = normal;
                summary.point = points[deepest_k];
                summary.penetration = max_pen;
                summary.impulse = 0.0f;

                u32 recorded_idx = kInvalidBody;
                if (out_contacts != nullptr && out_count < max_contacts) {
                    recorded_idx = out_count;
                    out_contacts[out_count++] = summary;
                }

                if (is_trigger_[a] != 0u || is_trigger_[b] != 0u) {
                    continue;
                }

                if (solver_contacts != nullptr && solver_out_idx != nullptr &&
                    solver_accum_jt1 != nullptr && solver_accum_jt2 != nullptr &&
                    solver_pos_primary != nullptr &&
                    solver_count + n_pts <= solver_cap) {
                    for (u32 k = 0u; k < n_pts; ++k) {
                        Contact3D mc{};
                        mc.body_a = a;
                        mc.body_b = b;
                        mc.normal = normal;
                        mc.point = points[k];
                        mc.penetration = pens[k];
                        mc.impulse = 0.0f;
                        solver_contacts[solver_count] = mc;
                        solver_out_idx[solver_count] = recorded_idx;
                        solver_accum_jt1[solver_count] = 0.0f;
                        solver_accum_jt2[solver_count] = 0.0f;
                        solver_pos_primary[solver_count] = (k == deepest_k) ? 1u : 0u;
                        ++solver_count;
                    }
                } else {
                    f32 total_imp = 0.0f;
                    for (u32 k = 0u; k < n_pts; ++k) {
                        Contact3D mc{};
                        mc.body_a = a;
                        mc.body_b = b;
                        mc.normal = normal;
                        mc.point = points[k];
                        mc.penetration = pens[k];
                        mc.impulse = 0.0f;
                        f32 accum_jt1 = 0.0f;
                        f32 accum_jt2 = 0.0f;
                        resolve_velocity_contact(mc, true, accum_jt1, accum_jt2);
                        total_imp += mc.impulse;
                        if (k == deepest_k) {
                            resolve_position_contact(mc);
                        }
                    }
                    if (recorded_idx != kInvalidBody && out_contacts != nullptr) {
                        out_contacts[recorded_idx].impulse = total_imp;
                    }
                }
            }
        }

        // Iterative impulse + Coulomb friction solver (deterministic fixed iteration count).
        // Group multi-point manifolds on the same (a, b) pair and solve them symmetrically
        // (Jacobi-averaged within the pair) so flat box landings produce ZERO phantom torque.
        // Restitution is applied only on iteration 0 so resting contacts never bounce.
        constexpr u32 kSolverIterations = 12u;
        for (u32 iter = 0u; iter < kSolverIterations; ++iter) {
            const bool apply_restitution = (iter == 0u);
            u32 k = 0u;
            while (k < solver_count) {
                const u32 pair_a = solver_contacts[k].body_a;
                const u32 pair_b = solver_contacts[k].body_b;
                u32 end = k + 1u;
                while (end < solver_count &&
                       solver_contacts[end].body_a == pair_a &&
                       solver_contacts[end].body_b == pair_b) {
                    ++end;
                }
                const u32 m_count = end - k;
                if (m_count == 1u) {
                    resolve_velocity_contact(solver_contacts[k], apply_restitution, solver_accum_jt1[k], solver_accum_jt2[k]);
                } else {
                    resolve_velocity_manifold(&solver_contacts[k], &solver_accum_jt1[k], &solver_accum_jt2[k], m_count, apply_restitution);
                }
                k = end;
            }
        }

        // Positional separation pass (once per body pair) & sum accumulated manifold impulses.
        for (u32 k = 0u; k < solver_count; ++k) {
            if (solver_pos_primary != nullptr && solver_pos_primary[k] != 0u) {
                resolve_position_contact(solver_contacts[k]);
            }
            const u32 out_idx = solver_out_idx[k];
            if (out_idx != kInvalidBody && out_contacts != nullptr) {
                out_contacts[out_idx].impulse += solver_contacts[k].impulse;
            }
        }

        // Sleeping threshold update for calm dynamic bodies (stacking stability).
        constexpr f32 kSleepLinVelSq = 0.04f;
        constexpr f32 kSleepAngVelSq = 0.04f;
        constexpr f32 kSleepTimeToSleep = 0.45f;
        for (u32 i = 0u; i < n_active; ++i) {
            const u32 id = active_ids[i];
            if (is_static_[id] != 0u || inv_mass_[id] <= 0.0f || sleeping_[id] != 0u) {
                continue;
            }
            const f32 lv_sq = vel_x_[id] * vel_x_[id] + vel_y_[id] * vel_y_[id] + vel_z_[id] * vel_z_[id];
            const f32 av_sq = ang_vel_x_[id] * ang_vel_x_[id] + ang_vel_y_[id] * ang_vel_y_[id] + ang_vel_z_[id] * ang_vel_z_[id];
            if (lv_sq < kSleepLinVelSq && av_sq < kSleepAngVelSq) {
                sleep_timer_[id] += dt;
                if (sleep_timer_[id] >= kSleepTimeToSleep) {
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
                    hit = ray_vs_body_obb(id, origin, d, best_t, t, n);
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
            h = fnv1a_64_value(h, sleeping_[id]);
            h = hash_f32(h, sleep_timer_[id]);
            h = fnv1a_64_value(h, generation_[id]);
        }
        return h;
    }

private:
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
                wake_body(other);
            }
        }
    }

    bool ray_vs_body_obb(u32 id, Vec3 origin, Vec3 dir, f32 max_t, f32& out_t, Vec3& out_n) const noexcept {
        const Vec3 p{pos_x_[id], pos_y_[id], pos_z_[id]};
        const Vec3 h{hx_[id], hy_[id], hz_[id]};
        if (std::fabs(rot_w_[id]) >= 0.99999f) {
            return ray_vs_aabb(origin, dir, max_t, AABB3::from_center_extents(p, h), out_t, out_n);
        }
        const Quat q = Quat{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]}.normalized();
        const Quat q_inv = q.conjugate();
        const Vec3 local_o = q_inv.rotate_vec(origin - p);
        const Vec3 local_d = q_inv.rotate_vec(dir);
        Vec3 local_n{};
        if (!ray_vs_aabb(local_o, local_d, max_t, AABB3::from_center_extents({0.0f, 0.0f, 0.0f}, h), out_t, local_n)) {
            return false;
        }
        out_n = q.rotate_vec(local_n);
        return true;
    }

    RaycastHit3D raycast_ccd_solid(u32 mover_id, Vec3 origin, Vec3 dir, f32 max_dist) const noexcept {
        RaycastHit3D best{};
        if (capacity_ == 0u || !std::isfinite(max_dist) || max_dist <= 0.0f) {
            return best;
        }
        f32 best_t = max_dist;
        for (u32 other = 0u; other < high_water_; ++other) {
            if (other == mover_id || active_[other] == 0u || is_trigger_[other] != 0u) {
                continue;
            }
            if (((layer_mask_[mover_id] & collide_mask_[other]) == 0u) ||
                ((layer_mask_[other] & collide_mask_[mover_id]) == 0u)) {
                continue;
            }
            f32 t = 0.0f;
            Vec3 n{};
            bool hit = false;
            const Vec3 p{pos_x_[other], pos_y_[other], pos_z_[other]};
            switch (static_cast<ShapeType>(shape_[other])) {
                case ShapeType::Sphere:
                    hit = ray_vs_sphere(origin, dir, best_t, Sphere{p, radius_[other]}, t, n);
                    break;
                case ShapeType::Capsule:
                    hit = ray_vs_capsule(origin, dir, best_t, Capsule{p, radius_[other], height_[other]}, t, n);
                    break;
                case ShapeType::AABB:
                default:
                    hit = ray_vs_body_obb(other, origin, dir, best_t, t, n);
                    break;
            }
            // Ignore t <= 1e-5 so an already-overlapping sphere does not freeze at prev_pos.
            if (hit && t > 1e-5f && t <= best_t && (!best.hit || t < best_t)) {
                best.hit = true;
                best.body = other;
                best.distance = t;
                best.normal = n;
                best.point = origin + dir * t;
                best_t = t;
            }
        }
        return best;
    }

    static void compute_tangent_basis(Vec3 n, Vec3& out_t1, Vec3& out_t2) noexcept {
        const Vec3 ref = (std::fabs(n.x) < 0.57735f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
        Vec3 c = n.cross(ref);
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

    Vec3 apply_inv_inertia_world(u32 id, Vec3 v) const noexcept {
        if (is_static_[id] != 0u || inv_mass_[id] <= 0.0f) {
            return {};
        }
        const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
        const Vec3 local = q.conjugate().rotate_vec(v);
        const Vec3 scaled{local.x * inv_inertia_x_[id], local.y * inv_inertia_y_[id], local.z * inv_inertia_z_[id]};
        return q.rotate_vec(scaled);
    }

    phys_adv::OBB3D make_obb(u32 id) const noexcept {
        const Quat q{rot_x_[id], rot_y_[id], rot_z_[id], rot_w_[id]};
        const Vec3 ax = q.rotate_vec({1.0f, 0.0f, 0.0f});
        const Vec3 ay = q.rotate_vec({0.0f, 1.0f, 0.0f});
        const Vec3 az = q.rotate_vec({0.0f, 0.0f, 1.0f});
        phys_adv::OBB3D obb{};
        obb.center = {pos_x_[id], pos_y_[id], pos_z_[id]};
        obb.half_extents = {hx_[id], hy_[id], hz_[id]};
        obb.axes[0] = {ax.x, ax.y, ax.z};
        obb.axes[1] = {ay.x, ay.y, ay.z};
        obb.axes[2] = {az.x, az.y, az.z};
        return obb;
    }

    // Generates up to 4 contact points for stable box-box / OBB-OBB stacking.
    u32 collide_bodies_manifold(u32 a, u32 b,
                                Vec3& out_normal,
                                Vec3* out_points,
                                f32* out_pens,
                                u32 max_pts) const noexcept {
        if (!out_points || !out_pens || max_pts == 0u) {
            return 0u;
        }
        Vec3 primary_pt{};
        f32 primary_pen = 0.0f;
        if (!collide_bodies(a, b, out_normal, primary_pt, primary_pen)) {
            return 0u;
        }

        const ShapeType sa = static_cast<ShapeType>(shape_[a]);
        const ShapeType sb = static_cast<ShapeType>(shape_[b]);
        if (sa == ShapeType::AABB && sb == ShapeType::AABB && max_pts >= 4u) {
            const bool upright = (std::fabs(rot_w_[a]) >= 0.99999f && std::fabs(rot_w_[b]) >= 0.99999f);
            if (upright) {
                const f32 ax_abs = std::fabs(out_normal.x);
                const f32 ay_abs = std::fabs(out_normal.y);
                const f32 az_abs = std::fabs(out_normal.z);
                const f32 a_min_x = pos_x_[a] - hx_[a], a_max_x = pos_x_[a] + hx_[a];
                const f32 a_min_y = pos_y_[a] - hy_[a], a_max_y = pos_y_[a] + hy_[a];
                const f32 a_min_z = pos_z_[a] - hz_[a], a_max_z = pos_z_[a] + hz_[a];
                const f32 b_min_x = pos_x_[b] - hx_[b], b_max_x = pos_x_[b] + hx_[b];
                const f32 b_min_y = pos_y_[b] - hy_[b], b_max_y = pos_y_[b] + hy_[b];
                const f32 b_min_z = pos_z_[b] - hz_[b], b_max_z = pos_z_[b] + hz_[b];

                f32 u0 = 0.0f, u1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
                u32 axis = 1u;
                if (ay_abs >= ax_abs && ay_abs >= az_abs) {
                    axis = 1u;
                    u0 = a_min_x > b_min_x ? a_min_x : b_min_x;
                    u1 = a_max_x < b_max_x ? a_max_x : b_max_x;
                    v0 = a_min_z > b_min_z ? a_min_z : b_min_z;
                    v1 = a_max_z < b_max_z ? a_max_z : b_max_z;
                } else if (ax_abs >= az_abs) {
                    axis = 0u;
                    u0 = a_min_y > b_min_y ? a_min_y : b_min_y;
                    u1 = a_max_y < b_max_y ? a_max_y : b_max_y;
                    v0 = a_min_z > b_min_z ? a_min_z : b_min_z;
                    v1 = a_max_z < b_max_z ? a_max_z : b_max_z;
                } else {
                    axis = 2u;
                    u0 = a_min_x > b_min_x ? a_min_x : b_min_x;
                    u1 = a_max_x < b_max_x ? a_max_x : b_max_x;
                    v0 = a_min_y > b_min_y ? a_min_y : b_min_y;
                    v1 = a_max_y < b_max_y ? a_max_y : b_max_y;
                }
                const f32 du = u1 - u0;
                const f32 dv = v1 - v0;
                if (du > 1e-3f && dv > 1e-3f) {
                    const f32 inset_u = du * 0.05f;
                    const f32 inset_v = dv * 0.05f;
                    const f32 us[2] = { u0 + inset_u, u1 - inset_u };
                    const f32 vs[2] = { v0 + inset_v, v1 - inset_v };
                    u32 k = 0u;
                    for (u32 ui = 0u; ui < 2u; ++ui) {
                        for (u32 vi = 0u; vi < 2u; ++vi) {
                            if (axis == 1u) {
                                out_points[k] = { us[ui], primary_pt.y, vs[vi] };
                            } else if (axis == 0u) {
                                out_points[k] = { primary_pt.x, us[ui], vs[vi] };
                            } else {
                                out_points[k] = { us[ui], vs[vi], primary_pt.z };
                            }
                            out_pens[k] = primary_pen;
                            ++k;
                        }
                    }
                    return 4u;
                }
            }
            // Rotated OBB-OBB: use the exact separating-axis contact point from intersect_obb_obb.
        }

        out_points[0] = primary_pt;
        out_pens[0] = primary_pen;
        return 1u;
    }

    // Narrow-phase: normal points from `a` toward `b`.
    bool collide_bodies(u32 a, u32 b, Vec3& out_normal, Vec3& out_point, f32& out_pen) const noexcept {
        const ShapeType sa = static_cast<ShapeType>(shape_[a]);
        const ShapeType sb = static_cast<ShapeType>(shape_[b]);
        const Vec3 pa{pos_x_[a], pos_y_[a], pos_z_[a]};
        const Vec3 pb{pos_x_[b], pos_y_[b], pos_z_[b]};

        if (sa == ShapeType::AABB && sb == ShapeType::AABB) {
            if (std::fabs(rot_w_[a]) < 0.99999f || std::fabs(rot_w_[b]) < 0.99999f) {
                const phys_adv::ContactInfo ci = phys_adv::intersect_obb_obb(make_obb(a), make_obb(b));
                if (!ci.hit) {
                    return false;
                }
                // intersect_obb_obb returns normal from B toward A; negate for A toward B.
                out_normal = {-ci.normal.x, -ci.normal.y, -ci.normal.z};
                out_point = {ci.point.x, ci.point.y, ci.point.z};
                out_pen = ci.penetration;
                return true;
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
            if (std::fabs(rot_w_[b]) < 0.99999f) {
                const phys_adv::ContactInfo ci = phys_adv::intersect_sphere_obb({pa.x, pa.y, pa.z}, radius_[a], make_obb(b));
                if (!ci.hit) {
                    return false;
                }
                // intersect_sphere_obb returns normal from OBB toward sphere; negate for Sphere -> OBB.
                out_normal = {-ci.normal.x, -ci.normal.y, -ci.normal.z};
                out_point = {ci.point.x, ci.point.y, ci.point.z};
                out_pen = ci.penetration;
                return true;
            }
            return collide_sphere_aabb(
                Sphere{pa, radius_[a]},
                AABB3::from_center_extents(pb, {hx_[b], hy_[b], hz_[b]}),
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::AABB && sb == ShapeType::Sphere) {
            if (std::fabs(rot_w_[a]) < 0.99999f) {
                const phys_adv::ContactInfo ci = phys_adv::intersect_sphere_obb({pb.x, pb.y, pb.z}, radius_[b], make_obb(a));
                if (!ci.hit) {
                    return false;
                }
                // Normal points from OBB (a) toward sphere (b).
                out_normal = {ci.normal.x, ci.normal.y, ci.normal.z};
                out_point = {ci.point.x, ci.point.y, ci.point.z};
                out_pen = ci.penetration;
                return true;
            }
            if (!collide_sphere_aabb(
                    Sphere{pb, radius_[b]},
                    AABB3::from_center_extents(pa, {hx_[a], hy_[a], hz_[a]}),
                    out_normal, out_point, out_pen)) {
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
            if (std::fabs(rot_w_[b]) < 0.99999f) {
                return collide_capsule_obb(
                    Capsule{pa, radius_[a], height_[a]},
                    pb, {hx_[b], hy_[b], hz_[b]},
                    {rot_x_[b], rot_y_[b], rot_z_[b], rot_w_[b]},
                    out_normal, out_point, out_pen);
            }
            return collide_capsule_aabb(
                Capsule{pa, radius_[a], height_[a]},
                AABB3::from_center_extents(pb, {hx_[b], hy_[b], hz_[b]}),
                out_normal, out_point, out_pen);
        }
        if (sa == ShapeType::AABB && sb == ShapeType::Capsule) {
            const bool ok = (std::fabs(rot_w_[a]) < 0.99999f)
                ? collide_capsule_obb(
                      Capsule{pb, radius_[b], height_[b]},
                      pa, {hx_[a], hy_[a], hz_[a]},
                      {rot_x_[a], rot_y_[a], rot_z_[a], rot_w_[a]},
                      out_normal, out_point, out_pen)
                : collide_capsule_aabb(
                      Capsule{pb, radius_[b], height_[b]},
                      AABB3::from_center_extents(pa, {hx_[a], hy_[a], hz_[a]}),
                      out_normal, out_point, out_pen);
            if (!ok) {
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

    void resolve_velocity_manifold(Contact3D* cs, f32* accum_jt1, f32* accum_jt2, u32 count, bool apply_restitution) noexcept {
        if (count == 0u) return;
        const u32 a = cs[0].body_a;
        const u32 b = cs[0].body_b;
        const f32 ima = inv_mass_[a];
        const f32 imb = inv_mass_[b];
        const f32 im_sum = ima + imb;
        if (im_sum <= 0.0f) return;

        // Snapshot pair velocities so all manifold points compute impulses symmetrically.
        const Vec3 va{vel_x_[a], vel_y_[a], vel_z_[a]};
        const Vec3 vb{vel_x_[b], vel_y_[b], vel_z_[b]};
        const Vec3 wa{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
        const Vec3 wb{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
        const f32 count_f = static_cast<f32>(count);
        const f32 raw_e = restitution_[a] > restitution_[b] ? restitution_[a] : restitution_[b];
        const f32 mu = std::sqrt(friction_[a] * friction_[b]);

        Vec3 sum_imp{};
        Vec3 sum_ta{};
        Vec3 sum_tb{};

        for (u32 k = 0u; k < count; ++k) {
            Contact3D& c = cs[k];
            const Vec3 ra{c.point.x - pos_x_[a], c.point.y - pos_y_[a], c.point.z - pos_z_[a]};
            const Vec3 rb{c.point.x - pos_x_[b], c.point.y - pos_y_[b], c.point.z - pos_z_[b]};
            const Vec3 rv = (vb + wb.cross(rb)) - (va + wa.cross(ra));

            const Vec3 rn_a = apply_inv_inertia_world(a, ra.cross(c.normal)).cross(ra);
            const Vec3 rn_b = apply_inv_inertia_world(b, rb.cross(c.normal)).cross(rb);
            const f32 eff_n = im_sum * count_f + c.normal.dot(rn_a + rn_b);
            if (eff_n > 1e-12f) {
                const f32 vel_along_n = rv.dot(c.normal);
                if (vel_along_n < 0.0f) {
                    const f32 e = (apply_restitution && vel_along_n <= -1.2f) ? raw_e : 0.0f;
                    const f32 dj = -(1.0f + e) * vel_along_n / eff_n;
                    const f32 prev_j = c.impulse;
                    const f32 new_j = (prev_j + dj > 0.0f) ? (prev_j + dj) : 0.0f;
                    const f32 applied_j = new_j - prev_j;
                    c.impulse = new_j;
                    const Vec3 imp_n = c.normal * applied_j;
                    sum_imp = sum_imp + imp_n;
                    sum_ta = sum_ta + ra.cross(imp_n);
                    sum_tb = sum_tb + rb.cross(imp_n);
                }
            }

            if (c.impulse > 0.0f && mu > 0.0f) {
                Vec3 t1{};
                Vec3 t2{};
                compute_tangent_basis(c.normal, t1, t2);
                const Vec3 rt1_a = apply_inv_inertia_world(a, ra.cross(t1)).cross(ra);
                const Vec3 rt1_b = apply_inv_inertia_world(b, rb.cross(t1)).cross(rb);
                const Vec3 rt2_a = apply_inv_inertia_world(a, ra.cross(t2)).cross(ra);
                const Vec3 rt2_b = apply_inv_inertia_world(b, rb.cross(t2)).cross(rb);
                const f32 eff_t1 = im_sum * count_f + t1.dot(rt1_a + rt1_b);
                const f32 eff_t2 = im_sum * count_f + t2.dot(rt2_a + rt2_b);
                f32 new_jt1 = accum_jt1[k] + (eff_t1 > 1e-12f ? (-rv.dot(t1) / eff_t1) : 0.0f);
                f32 new_jt2 = accum_jt2[k] + (eff_t2 > 1e-12f ? (-rv.dot(t2) / eff_t2) : 0.0f);
                const f32 max_jt = c.impulse * mu;
                const f32 jt_sq = new_jt1 * new_jt1 + new_jt2 * new_jt2;
                if (jt_sq > max_jt * max_jt) {
                    const f32 s = max_jt / std::sqrt(jt_sq);
                    new_jt1 *= s;
                    new_jt2 *= s;
                }
                const f32 applied_jt1 = new_jt1 - accum_jt1[k];
                const f32 applied_jt2 = new_jt2 - accum_jt2[k];
                accum_jt1[k] = new_jt1;
                accum_jt2[k] = new_jt2;
                const Vec3 imp_t = t1 * applied_jt1 + t2 * applied_jt2;
                sum_imp = sum_imp + imp_t;
                sum_ta = sum_ta + ra.cross(imp_t);
                sum_tb = sum_tb + rb.cross(imp_t);
            }
        }

        vel_x_[a] -= sum_imp.x * ima;
        vel_y_[a] -= sum_imp.y * ima;
        vel_z_[a] -= sum_imp.z * ima;
        vel_x_[b] += sum_imp.x * imb;
        vel_y_[b] += sum_imp.y * imb;
        vel_z_[b] += sum_imp.z * imb;

        const Vec3 dwa = apply_inv_inertia_world(a, sum_ta);
        const Vec3 dwb = apply_inv_inertia_world(b, sum_tb);
        ang_vel_x_[a] -= dwa.x;
        ang_vel_y_[a] -= dwa.y;
        ang_vel_z_[a] -= dwa.z;
        ang_vel_x_[b] += dwb.x;
        ang_vel_y_[b] += dwb.y;
        ang_vel_z_[b] += dwb.z;
    }

    void resolve_velocity_contact(Contact3D& c, bool apply_restitution, f32& accum_jt1, f32& accum_jt2) noexcept {
        const u32 a = c.body_a;
        const u32 b = c.body_b;
        const f32 ima = inv_mass_[a];
        const f32 imb = inv_mass_[b];
        const f32 im_sum = ima + imb;
        if (im_sum <= 0.0f) {
            return;
        }

        const Vec3 ra{c.point.x - pos_x_[a], c.point.y - pos_y_[a], c.point.z - pos_z_[a]};
        const Vec3 rb{c.point.x - pos_x_[b], c.point.y - pos_y_[b], c.point.z - pos_z_[b]};
        const Vec3 wa{ang_vel_x_[a], ang_vel_y_[a], ang_vel_z_[a]};
        const Vec3 wb{ang_vel_x_[b], ang_vel_y_[b], ang_vel_z_[b]};
        const Vec3 va{vel_x_[a], vel_y_[a], vel_z_[a]};
        const Vec3 vb{vel_x_[b], vel_y_[b], vel_z_[b]};
        const Vec3 vpa = va + wa.cross(ra);
        const Vec3 vpb = vb + wb.cross(rb);
        const Vec3 rv = vpb - vpa;

        const Vec3 rn_a = apply_inv_inertia_world(a, ra.cross(c.normal)).cross(ra);
        const Vec3 rn_b = apply_inv_inertia_world(b, rb.cross(c.normal)).cross(rb);
        const f32 eff_n = im_sum + c.normal.dot(rn_a + rn_b);
        if (eff_n <= 1e-12f) {
            return;
        }

        const f32 vel_along_n = rv.dot(c.normal);
        if (vel_along_n < 0.0f) {
            const f32 raw_e = restitution_[a] > restitution_[b] ? restitution_[a] : restitution_[b];
            const f32 e = (apply_restitution && vel_along_n <= -1.2f) ? raw_e : 0.0f;
            const f32 dj = -(1.0f + e) * vel_along_n / eff_n;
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

            const Vec3 dwa = apply_inv_inertia_world(a, ra.cross(imp_n));
            const Vec3 dwb = apply_inv_inertia_world(b, rb.cross(imp_n));
            ang_vel_x_[a] -= dwa.x;
            ang_vel_y_[a] -= dwa.y;
            ang_vel_z_[a] -= dwa.z;
            ang_vel_x_[b] += dwb.x;
            ang_vel_y_[b] += dwb.y;
            ang_vel_z_[b] += dwb.z;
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
        const Vec3 va2{vel_x_[a], vel_y_[a], vel_z_[a]};
        const Vec3 vb2{vel_x_[b], vel_y_[b], vel_z_[b]};
        const Vec3 rv_after = (vb2 + wb2.cross(rb)) - (va2 + wa2.cross(ra));
        Vec3 t1{};
        Vec3 t2{};
        compute_tangent_basis(c.normal, t1, t2);
        const Vec3 rt1_a = apply_inv_inertia_world(a, ra.cross(t1)).cross(ra);
        const Vec3 rt1_b = apply_inv_inertia_world(b, rb.cross(t1)).cross(rb);
        const Vec3 rt2_a = apply_inv_inertia_world(a, ra.cross(t2)).cross(ra);
        const Vec3 rt2_b = apply_inv_inertia_world(b, rb.cross(t2)).cross(rb);
        const f32 eff_t1 = im_sum + t1.dot(rt1_a + rt1_b);
        const f32 eff_t2 = im_sum + t2.dot(rt2_a + rt2_b);
        f32 new_jt1 = accum_jt1 + (eff_t1 > 1e-12f ? (-rv_after.dot(t1) / eff_t1) : 0.0f);
        f32 new_jt2 = accum_jt2 + (eff_t2 > 1e-12f ? (-rv_after.dot(t2) / eff_t2) : 0.0f);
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

        const Vec3 dwa = apply_inv_inertia_world(a, ra.cross(imp_t));
        const Vec3 dwb = apply_inv_inertia_world(b, rb.cross(imp_t));
        ang_vel_x_[a] -= dwa.x;
        ang_vel_y_[a] -= dwa.y;
        ang_vel_z_[a] -= dwa.z;
        ang_vel_x_[b] += dwb.x;
        ang_vel_y_[b] += dwb.y;
        ang_vel_z_[b] += dwb.z;
    }

    void resolve_position_contact(const Contact3D& c) noexcept {
        const u32 a = c.body_a;
        const u32 b = c.body_b;
        const f32 ima = inv_mass_[a];
        const f32 imb = inv_mass_[b];
        const f32 im_sum = ima + imb;
        if (im_sum <= 0.0f) {
            return;
        }
        constexpr f32 kSlop = 0.001f;
        constexpr f32 kPercent = 0.65f;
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

    u32 capacity_ = 0u;
    u32 high_water_ = 0u;
    u32 active_count_ = 0u;
    u32 free_count_ = 0u;
};

}  // namespace geai::physics3d
