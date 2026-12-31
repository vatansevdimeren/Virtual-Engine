// ============================================================================
// File Purpose & Data-Flow Overview: host_bridge_physics.cpp
// ============================================================================
// Implements 3D simulation and spatial query callbacks backed by
// `FrameCaptureBuffer`:
//   - Lazily initializes `PhysicsWorld3D` inside `physics_3d_arena`
//     (capacity `kMaxHostPhysics3DBodies = 2048`).
//   - Exposes rigid bodies (box/sphere/capsule), materials, collision filters,
//     joints, impulses/forces/torques, sleep state, contact polling, raycasts,
//     sphere overlaps/casts, and the auto-step-up 3D character controller.
//   - Provides 3D camera picking (`screen_to_ray_3d`, `world_to_screen_3d`),
//     dynamic 3D NavMesh pathfinding, and analytical two-bone 3D IK.
// ============================================================================

#include "agent/host_bridge.hpp"
#include "agent/agent_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace geai::agent {

// ============================================================================
// Internal 3D Physics World Initialization Helper
// ============================================================================

namespace {

constexpr u32 kMaxHostPhysics3DBodies = 2048u;

struct CameraBasisLH {
    geai::gpu::Vec3 right{};
    geai::gpu::Vec3 up{};
    geai::gpu::Vec3 forward{};
};

// Computes orthonormal left-handed camera basis vectors with a safe fallback
// when the camera looks nearly straight along `camera.up`.
CameraBasisLH compute_camera_basis_lh(const geai::gpu::Camera3D& camera) noexcept {
    const f32 fx = camera.target.x - camera.pos.x;
    const f32 fy = camera.target.y - camera.pos.y;
    const f32 fz = camera.target.z - camera.pos.z;
    const f32 forward_len = std::sqrt(fx * fx + fy * fy + fz * fz);
    const f32 zx = (forward_len > 1e-6f) ? (fx / forward_len) : 0.0f;
    const f32 zy = (forward_len > 1e-6f) ? (fy / forward_len) : 0.0f;
    const f32 zz = (forward_len > 1e-6f) ? (fz / forward_len) : 1.0f;

    f32 ux = camera.up.x;
    f32 uy = camera.up.y;
    f32 uz = camera.up.z;
    f32 rx = uy * zz - uz * zy;
    f32 ry = uz * zx - ux * zz;
    f32 rz = ux * zy - uy * zx;
    f32 right_len = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (right_len <= 1e-5f) {
        ux = 0.0f;
        uy = (std::fabs(zy) > 0.98f) ? 0.0f : 1.0f;
        uz = (std::fabs(zy) > 0.98f) ? 1.0f : 0.0f;
        rx = uy * zz - uz * zy;
        ry = uz * zx - ux * zz;
        rz = ux * zy - uy * zx;
        right_len = std::sqrt(rx * rx + ry * ry + rz * rz);
    }
    const f32 inv_right_len = (right_len > 1e-6f) ? (1.0f / right_len) : 1.0f;
    rx *= inv_right_len;
    ry *= inv_right_len;
    rz *= inv_right_len;

    const f32 yx = zy * rz - zz * ry;
    const f32 yy = zz * rx - zx * rz;
    const f32 yz = zx * ry - zy * rx;

    return CameraBasisLH{
        {rx, ry, rz},
        {yx, yy, yz},
        {zx, zy, zz},
    };
}

bool ensure_physics_3d_initialized(FrameCaptureBuffer* frame_buffer) noexcept {
    if (frame_buffer == nullptr) {
        return false;
    }
    if (frame_buffer->physics_3d.capacity() == 0u) {
        if (!frame_buffer->physics_3d_arena.is_initialized()) {
            if (!frame_buffer->physics_3d_arena.init(1024ULL * 1024ULL, 256ULL * 1024ULL, geai::memory::MEM_PHYSICS)) {
                return false;
            }
        }
        frame_buffer->physics_3d_arena.reset();
        if (!frame_buffer->physics_3d.init(kMaxHostPhysics3DBodies, frame_buffer->physics_3d_arena)) {
            return false;
        }
        frame_buffer->physics_3d_layers.assign(kMaxHostPhysics3DBodies, 0u);
        frame_buffer->physics_3d_bodies.assign(kMaxHostPhysics3DBodies, HostBodyMeta{});
    }
    return true;
}

}  // namespace

// ============================================================================
// 3D Physics World Callbacks
// ============================================================================

void cb_physics_3d_clear(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d_arena.is_initialized()) {
        buf->physics_3d_arena.reset();
        (void)buf->physics_3d.init(kMaxHostPhysics3DBodies, buf->physics_3d_arena);
        buf->physics_3d_layers.assign(buf->physics_3d.capacity(), 0u);
        buf->physics_3d_bodies.assign(buf->physics_3d.capacity(), HostBodyMeta{});
    } else {
        buf->physics_3d_layers.clear();
        buf->physics_3d_bodies.clear();
    }
}

uint32_t cb_physics_3d_add_box(void* user,
                               float min_x, float min_y, float min_z,
                               float max_x, float max_y, float max_z,
                               uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(min_x) || !finite_f32(min_y) || !finite_f32(min_z) ||
        !finite_f32(max_x) || !finite_f32(max_y) || !finite_f32(max_z)) {
        record_anomaly(buf, "physics_3d_add_box", "non-finite box bounds");
        set_host_error(buf, "physics_3d_add_box: non-finite box bounds");
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        set_host_error(buf, "physics_3d_add_box: failed to initialize physics world");
        return geai::physics3d::kInvalidBody;
    }
    const f32 x0 = std::min(min_x, max_x);
    const f32 x1 = std::max(min_x, max_x);
    const f32 y0 = std::min(min_y, max_y);
    const f32 y1 = std::max(min_y, max_y);
    const f32 z0 = std::min(min_z, max_z);
    const f32 z1 = std::max(min_z, max_z);

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {(x0 + x1) * 0.5f, (y0 + y1) * 0.5f, (z0 + z1) * 0.5f};
    desc.half_extents = {
        std::max((x1 - x0) * 0.5f, 0.001f),
        std::max((y1 - y0) * 0.5f, 0.001f),
        std::max((z1 - z0) * 0.5f, 0.001f),
    };
    desc.shape = geai::physics3d::ShapeType::AABB;
    desc.is_static = 1u;
    desc.inv_mass = 0.0f;
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
        buf->physics_3d_bodies[id] = HostBodyMeta{desc.shape, 0.0f, 0.0f, desc.is_static};
        clear_host_error(buf);
    } else if (id == geai::physics3d::kInvalidBody) {
        set_host_error(buf, "physics_3d_add_box: physics body capacity reached");
    }
    return id;
}

uint32_t cb_physics_3d_add_dynamic_box(void* user,
                                       float cx, float cy, float cz,
                                       float hx, float hy, float hz,
                                       float mass,
                                       uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(hx) || !finite_f32(hy) || !finite_f32(hz) ||
        !finite_f32(mass) || hx <= 0.0f || hy <= 0.0f || hz <= 0.0f ||
        mass < 1e-6f || !finite_f32(1.0f / mass)) {
        record_anomaly(buf, "physics_3d_add_dynamic_box", "invalid extents or mass");
        set_host_error(buf, "physics_3d_add_dynamic_box: invalid extents or mass");
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        set_host_error(buf, "physics_3d_add_dynamic_box: failed to initialize physics world");
        return geai::physics3d::kInvalidBody;
    }

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {cx, cy, cz};
    desc.half_extents = {
        std::max(hx, 0.001f),
        std::max(hy, 0.001f),
        std::max(hz, 0.001f),
    };
    desc.shape = geai::physics3d::ShapeType::AABB;
    desc.is_static = 0u;
    desc.inv_mass = 1.0f / mass;
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
        buf->physics_3d_bodies[id] = HostBodyMeta{desc.shape, 0.0f, 0.0f, desc.is_static};
        clear_host_error(buf);
    } else if (id == geai::physics3d::kInvalidBody) {
        set_host_error(buf, "physics_3d_add_dynamic_box: physics body capacity reached");
    }
    return id;
}

uint32_t cb_physics_3d_add_sphere(void* user,
                                  float cx, float cy, float cz,
                                  float radius, float mass,
                                  uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || !finite_f32(mass) || radius <= 0.0f ||
        mass < 0.0f || (mass > 0.0f && (mass < 1e-6f || !finite_f32(1.0f / mass)))) {
        record_anomaly(buf, "physics_3d_add_sphere", "invalid radius or mass");
        set_host_error(buf, "physics_3d_add_sphere: invalid radius or mass");
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        set_host_error(buf, "physics_3d_add_sphere: failed to initialize physics world");
        return geai::physics3d::kInvalidBody;
    }

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {cx, cy, cz};
    const f32 r = std::max(radius, 0.001f);
    desc.radius = r;
    desc.half_extents = {r, r, r};
    desc.shape = geai::physics3d::ShapeType::Sphere;
    if (mass == 0.0f) {
        desc.is_static = 1u;
        desc.inv_mass = 0.0f;
    } else {
        desc.is_static = 0u;
        desc.inv_mass = 1.0f / mass;
    }
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
        buf->physics_3d_bodies[id] = HostBodyMeta{desc.shape, r, 0.0f, desc.is_static};
        clear_host_error(buf);
    } else if (id == geai::physics3d::kInvalidBody) {
        set_host_error(buf, "physics_3d_add_sphere: physics body capacity reached");
    }
    return id;
}

uint32_t cb_physics_3d_add_capsule(void* user,
                                   float cx, float cy, float cz,
                                   float radius, float half_height, float mass,
                                   uint32_t layer_mask) {
    if (!user) {
        return geai::physics3d::kInvalidBody;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || !finite_f32(half_height) || !finite_f32(mass) ||
        radius <= 0.0f || half_height < 0.0f || mass < 0.0f ||
        (mass > 0.0f && (mass < 1e-6f || !finite_f32(1.0f / mass)))) {
        record_anomaly(buf, "physics_3d_add_capsule", "invalid radius, half_height, or mass");
        set_host_error(buf, "physics_3d_add_capsule: invalid radius, half_height, or mass");
        return geai::physics3d::kInvalidBody;
    }
    if (!ensure_physics_3d_initialized(buf)) {
        set_host_error(buf, "physics_3d_add_capsule: failed to initialize physics world");
        return geai::physics3d::kInvalidBody;
    }

    geai::physics3d::BodyDesc3D desc{};
    desc.pos = {cx, cy, cz};
    const f32 r = std::max(radius, 0.001f);
    const f32 hh = std::max(half_height, 0.0f);
    desc.radius = r;
    desc.height = 2.0f * (hh + r);
    desc.half_extents = {r, hh + r, r};
    desc.shape = geai::physics3d::ShapeType::Capsule;
    if (mass == 0.0f) {
        desc.is_static = 1u;
        desc.inv_mass = 0.0f;
    } else {
        desc.is_static = 0u;
        desc.inv_mass = 1.0f / mass;
    }
    desc.layer_mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    desc.collide_mask = 0xFFFFFFFFu;

    const u32 id = buf->physics_3d.add_body(desc);
    if (id != geai::physics3d::kInvalidBody && id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[id] = desc.layer_mask;
        buf->physics_3d_bodies[id] = HostBodyMeta{desc.shape, r, hh, desc.is_static};
        clear_host_error(buf);
    } else if (id == geai::physics3d::kInvalidBody) {
        set_host_error(buf, "physics_3d_add_capsule: physics body capacity reached");
    }
    return id;
}

int cb_physics_3d_remove_body(void* user, uint32_t body_id) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_remove_body: invalid or inactive body id");
        return 0;
    }
    buf->physics_3d.remove_body(body_id);
    if (body_id < buf->physics_3d_layers.size()) {
        buf->physics_3d_layers[body_id] = 0u;
    }
    if (body_id < buf->physics_3d_bodies.size()) {
        buf->physics_3d_bodies[body_id] = HostBodyMeta{};
    }
    clear_host_error(buf);
    return 1;
}

void cb_physics_3d_step(void* user, float dt, float gravity_y) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(dt) || !finite_f32(gravity_y) || dt < 0.0f) {
        record_anomaly(buf, "physics_3d_step", "invalid or non-finite dt/gravity_y");
        set_host_error(buf, "physics_3d_step: invalid or non-finite dt/gravity_y");
        return;
    }
    if (dt == 0.0f || buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return;
    }
    const f32 clamped_dt = std::clamp(dt, 0.0f, 0.1f);
    alignas(64) thread_local geai::byte scratch_buf[256u * 1024u];
    geai::memory::FrameStackAllocator scratch;
    if (!scratch.init_external(scratch_buf, sizeof(scratch_buf))) {
        set_host_error(buf, "physics_3d_step: failed to initialize scratch allocator");
        return;
    }
    (void)buf->physics_3d.step(scratch, clamped_dt, {0.0f, gravity_y, 0.0f}, nullptr, 0u);
    clear_host_error(buf);
}

int cb_physics_3d_get_body_pos(void* user,
                               uint32_t body_id,
                               float* out_x, float* out_y, float* out_z) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_get_body_pos: invalid or inactive body id");
        return 0;
    }
    const geai::physics3d::Vec3 pos = buf->physics_3d.position(body_id);
    if (!finite_f32(pos.x) || !finite_f32(pos.y) || !finite_f32(pos.z)) {
        record_anomaly(buf, "physics_3d_get_body_pos", "non-finite body position");
        set_host_error(buf, "physics_3d_get_body_pos: non-finite body position");
        return 0;
    }
    if (out_x) *out_x = pos.x;
    if (out_y) *out_y = pos.y;
    if (out_z) *out_z = pos.z;
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_set_body_vel(void* user,
                               uint32_t body_id,
                               float vx, float vy, float vz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(vx) || !finite_f32(vy) || !finite_f32(vz)) {
        record_anomaly(buf, "physics_3d_set_body_vel", "non-finite velocity");
        set_host_error(buf, "physics_3d_set_body_vel: non-finite velocity");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_vel: invalid or inactive body id");
        return 0;
    }
    buf->physics_3d.set_velocity(body_id, {vx, vy, vz});
    clear_host_error(buf);
    return 1;
}

// ============================================================================
// ABI v5.1 Rigid-Body Rotation, Angular Velocity, Impulse, Sleep & Contacts
// ============================================================================

int cb_physics_3d_get_body_rot(void* user, uint32_t body_id,
                               float* out_qx, float* out_qy, float* out_qz, float* out_qw) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_get_body_rot: invalid or inactive body id");
        return 0;
    }
    const geai::physics3d::Quat q = buf->physics_3d.orientation(body_id);
    if (!finite_f32(q.x) || !finite_f32(q.y) || !finite_f32(q.z) || !finite_f32(q.w)) {
        record_anomaly(buf, "physics_3d_get_body_rot", "non-finite orientation quaternion");
        set_host_error(buf, "physics_3d_get_body_rot: non-finite orientation");
        return 0;
    }
    if (out_qx) *out_qx = q.x;
    if (out_qy) *out_qy = q.y;
    if (out_qz) *out_qz = q.z;
    if (out_qw) *out_qw = q.w;
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_set_body_rot(void* user, uint32_t body_id,
                               float qx, float qy, float qz, float qw) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(qx) || !finite_f32(qy) || !finite_f32(qz) || !finite_f32(qw)) {
        record_anomaly(buf, "physics_3d_set_body_rot", "non-finite orientation quaternion");
        set_host_error(buf, "physics_3d_set_body_rot: non-finite orientation");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_rot: invalid or inactive body id");
        return 0;
    }
    buf->physics_3d.set_orientation(body_id, {qx, qy, qz, qw});
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_get_body_ang_vel(void* user, uint32_t body_id,
                                   float* out_wx, float* out_wy, float* out_wz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_get_body_ang_vel: invalid or inactive body id");
        return 0;
    }
    const geai::physics3d::Vec3 w = buf->physics_3d.angular_velocity(body_id);
    if (!finite_f32(w.x) || !finite_f32(w.y) || !finite_f32(w.z)) {
        record_anomaly(buf, "physics_3d_get_body_ang_vel", "non-finite angular velocity");
        set_host_error(buf, "physics_3d_get_body_ang_vel: non-finite angular velocity");
        return 0;
    }
    if (out_wx) *out_wx = w.x;
    if (out_wy) *out_wy = w.y;
    if (out_wz) *out_wz = w.z;
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_set_body_ang_vel(void* user, uint32_t body_id,
                                   float wx, float wy, float wz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(wx) || !finite_f32(wy) || !finite_f32(wz)) {
        record_anomaly(buf, "physics_3d_set_body_ang_vel", "non-finite angular velocity");
        set_host_error(buf, "physics_3d_set_body_ang_vel: non-finite angular velocity");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_ang_vel: invalid or inactive body id");
        return 0;
    }
    buf->physics_3d.set_angular_velocity(body_id, {wx, wy, wz});
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_apply_impulse_at_point(void* user, uint32_t body_id,
                                         float ix, float iy, float iz,
                                         float px, float py, float pz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(ix) || !finite_f32(iy) || !finite_f32(iz) ||
        !finite_f32(px) || !finite_f32(py) || !finite_f32(pz)) {
        record_anomaly(buf, "physics_3d_apply_impulse_at_point", "non-finite impulse or point");
        set_host_error(buf, "physics_3d_apply_impulse_at_point: non-finite impulse or point");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_apply_impulse_at_point: invalid or inactive body id");
        return 0;
    }
    const bool ok = buf->physics_3d.apply_impulse_at_point(body_id, {ix, iy, iz}, {px, py, pz});
    if (!ok) {
        set_host_error(buf, "physics_3d_apply_impulse_at_point: static or invalid body");
        return 0;
    }
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_set_body_sleeping(void* user, uint32_t body_id, uint32_t sleeping) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_sleeping: invalid or inactive body id");
        return 0;
    }
    buf->physics_3d.set_sleeping(body_id, sleeping != 0u);
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_is_body_sleeping(void* user, uint32_t body_id) {
    if (!user) {
        return 0;
    }
    const auto* buf = static_cast<const FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        return 0;
    }
    return buf->physics_3d.is_sleeping(body_id) ? 1 : 0;
}

uint32_t cb_physics_3d_poll_contacts(void* user, GeaiPhysicsContact3D* out_contacts, uint32_t max_contacts) {
    if (!user || !out_contacts || max_contacts == 0u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u) {
        return 0u;
    }
    const u32 cap = std::min<u32>(max_contacts, geai::physics3d::PhysicsWorld3D::kMaxLastStepContacts);
    geai::physics3d::Contact3D raw[geai::physics3d::PhysicsWorld3D::kMaxLastStepContacts]{};
    const u32 count = buf->physics_3d.poll_contacts(raw, cap);
    for (u32 i = 0u; i < count; ++i) {
        out_contacts[i].body_a = raw[i].body_a;
        out_contacts[i].body_b = raw[i].body_b;
        out_contacts[i].px = raw[i].point.x;
        out_contacts[i].py = raw[i].point.y;
        out_contacts[i].pz = raw[i].point.z;
        out_contacts[i].nx = raw[i].normal.x;
        out_contacts[i].ny = raw[i].normal.y;
        out_contacts[i].nz = raw[i].normal.z;
        out_contacts[i].penetration = raw[i].penetration;
        out_contacts[i].normal_impulse = raw[i].impulse;
    }
    return count;
}

// ============================================================================
// ABI v5.2 Physics Materials, Filters, Joints, Multi-Hit Raycast & SphereCast
// ============================================================================

int cb_physics_3d_set_body_material(void* user, uint32_t body_id, float friction, float restitution) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(friction) || !finite_f32(restitution) || friction < 0.0f || restitution < 0.0f) {
        record_anomaly(buf, "physics_3d_set_body_material", "invalid or non-finite friction/restitution");
        set_host_error(buf, "physics_3d_set_body_material: invalid or non-finite friction/restitution");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_material: invalid or inactive body id");
        return 0;
    }
    const bool ok = buf->physics_3d.set_body_material(body_id, friction, restitution);
    if (ok) {
        clear_host_error(buf);
    } else {
        set_host_error(buf, "physics_3d_set_body_material: failed to set material");
    }
    return ok ? 1 : 0;
}

int cb_physics_3d_set_body_filter(void* user, uint32_t body_id,
                                  uint32_t layer_mask, uint32_t collide_mask,
                                  uint32_t is_trigger) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_filter: invalid or inactive body id");
        return 0;
    }
    const bool ok = buf->physics_3d.set_body_filter(body_id, layer_mask, collide_mask, is_trigger != 0u);
    if (ok) {
        if (body_id < buf->physics_3d_layers.size()) {
            buf->physics_3d_layers[body_id] = layer_mask;
        }
        clear_host_error(buf);
    } else {
        set_host_error(buf, "physics_3d_set_body_filter: failed to set filter");
    }
    return ok ? 1 : 0;
}

uint32_t cb_physics_3d_add_joint(void* user, const GeaiPhysicsJoint3D* joint) {
    if (!user) {
        return 0xFFFFFFFFu;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!joint) {
        record_anomaly(buf, "physics_3d_add_joint", "null joint descriptor");
        set_host_error(buf, "physics_3d_add_joint: null joint descriptor");
        return 0xFFFFFFFFu;
    }
    if (!finite_f32(joint->anchor_a_x) || !finite_f32(joint->anchor_a_y) || !finite_f32(joint->anchor_a_z) ||
        !finite_f32(joint->anchor_b_x) || !finite_f32(joint->anchor_b_y) || !finite_f32(joint->anchor_b_z) ||
        !finite_f32(joint->rest_length) || !finite_f32(joint->stiffness) || !finite_f32(joint->damping) ||
        joint->rest_length < 0.0f || joint->stiffness < 0.0f || joint->damping < 0.0f) {
        record_anomaly(buf, "physics_3d_add_joint", "invalid or non-finite joint parameters");
        set_host_error(buf, "physics_3d_add_joint: invalid or non-finite joint parameters");
        return 0xFFFFFFFFu;
    }
    if (buf->physics_3d.capacity() == 0u) {
        set_host_error(buf, "physics_3d_add_joint: physics world not initialized");
        return 0xFFFFFFFFu;
    }
    geai::physics3d::Joint3D desc{};
    desc.id = 0u;
    desc.body_a = joint->body_a;
    desc.body_b = joint->body_b;
    desc.anchor_a[0] = joint->anchor_a_x;
    desc.anchor_a[1] = joint->anchor_a_y;
    desc.anchor_a[2] = joint->anchor_a_z;
    desc.anchor_b[0] = joint->anchor_b_x;
    desc.anchor_b[1] = joint->anchor_b_y;
    desc.anchor_b[2] = joint->anchor_b_z;
    desc.rest_length = joint->rest_length;
    desc.stiffness = joint->stiffness;
    desc.damping = joint->damping;
    desc.kind = joint->kind;
    desc.active = 1u;
    const u32 id = buf->physics_3d.add_joint(desc);
    if (id == 0u || id == 0xFFFFFFFFu) {
        set_host_error(buf, "physics_3d_add_joint: joint limit reached or invalid body ids");
    } else {
        clear_host_error(buf);
    }
    return id;
}

int cb_physics_3d_remove_joint(void* user, uint32_t joint_id) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u) {
        return 0;
    }
    const bool ok = buf->physics_3d.remove_joint(joint_id);
    if (ok) {
        clear_host_error(buf);
    } else {
        set_host_error(buf, "physics_3d_remove_joint: invalid or inactive joint id");
    }
    return ok ? 1 : 0;
}

uint32_t cb_physics_3d_raycast_all(void* user,
                                   float ox, float oy, float oz,
                                   float dx, float dy, float dz,
                                   float max_dist,
                                   uint32_t layer_mask,
                                   GeaiRaycastHit3D* out_hits,
                                   uint32_t max_hits) {
    if (!user || !out_hits || max_hits == 0u) {
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(ox) || !finite_f32(oy) || !finite_f32(oz) ||
        !finite_f32(dx) || !finite_f32(dy) || !finite_f32(dz) ||
        !finite_f32(max_dist) || max_dist < 0.0f) {
        record_anomaly(buf, "physics_3d_raycast_all", "invalid or non-finite ray arguments");
        set_host_error(buf, "physics_3d_raycast_all: invalid or non-finite ray arguments");
        return 0u;
    }
    clear_host_error(buf);
    if (buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return 0u;
    }
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    const u32 cap = std::min<u32>(max_hits, 256u);
    std::vector<geai::physics3d::RaycastHit3D> raw(cap);
    const u32 count = buf->physics_3d.raycast_all(ox, oy, oz, dx, dy, dz, max_dist, mask, raw.data(), cap);
    for (u32 i = 0u; i < count; ++i) {
        out_hits[i].hit = raw[i].hit ? 1u : 0u;
        out_hits[i].body_id = raw[i].body;
        out_hits[i].t = raw[i].distance;
        out_hits[i].px = raw[i].point.x;
        out_hits[i].py = raw[i].point.y;
        out_hits[i].pz = raw[i].point.z;
        out_hits[i].nx = raw[i].normal.x;
        out_hits[i].ny = raw[i].normal.y;
        out_hits[i].nz = raw[i].normal.z;
    }
    return count;
}

int cb_physics_3d_sphere_cast(void* user,
                              float ox, float oy, float oz,
                              float dx, float dy, float dz,
                              float radius,
                              float max_dist,
                              uint32_t layer_mask,
                              GeaiSphereCastHit3D* out_hit) {
    if (out_hit) {
        *out_hit = GeaiSphereCastHit3D{};
        out_hit->body_id = geai::physics3d::kInvalidBody;
    }
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(ox) || !finite_f32(oy) || !finite_f32(oz) ||
        !finite_f32(dx) || !finite_f32(dy) || !finite_f32(dz) ||
        !finite_f32(radius) || !finite_f32(max_dist) ||
        radius < 0.0f || max_dist < 0.0f) {
        record_anomaly(buf, "physics_3d_sphere_cast", "invalid or non-finite sphere_cast arguments");
        set_host_error(buf, "physics_3d_sphere_cast: invalid or non-finite sphere_cast arguments");
        return 0;
    }
    clear_host_error(buf);
    if (buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return 0;
    }
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    const auto h = buf->physics_3d.sphere_cast(ox, oy, oz, dx, dy, dz, radius, max_dist, mask);
    if (!h.hit) {
        return 0;
    }
    if (out_hit) {
        out_hit->hit = 1u;
        out_hit->body_id = h.body_id;
        out_hit->distance = h.distance;
        out_hit->hx = h.hx;
        out_hit->hy = h.hy;
        out_hit->hz = h.hz;
        out_hit->nx = h.nx;
        out_hit->ny = h.ny;
        out_hit->nz = h.nz;
    }
    return 1;
}

int cb_physics_3d_raycast(void* user,
                          float ox, float oy, float oz,
                          float dx, float dy, float dz,
                          float max_dist,
                          uint32_t layer_mask,
                          GeaiRaycastHit3D* out_hit) {
    if (out_hit) {
        *out_hit = GeaiRaycastHit3D{};
        out_hit->body_id = geai::physics3d::kInvalidBody;
    }
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(ox) || !finite_f32(oy) || !finite_f32(oz) ||
        !finite_f32(dx) || !finite_f32(dy) || !finite_f32(dz) ||
        !finite_f32(max_dist) || max_dist < 0.0f) {
        record_anomaly(buf, "physics_3d_raycast", "invalid or non-finite ray arguments");
        set_host_error(buf, "physics_3d_raycast: invalid or non-finite ray arguments");
        return 0;
    }
    clear_host_error(buf);
    if (buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return 0;
    }
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    const geai::physics3d::RaycastHit3D h =
        buf->physics_3d.raycast({ox, oy, oz}, {dx, dy, dz}, max_dist, mask);
    if (!h.hit) {
        return 0;
    }
    if (out_hit) {
        out_hit->hit = 1u;
        out_hit->body_id = h.body;
        out_hit->t = h.distance;
        out_hit->px = h.point.x;
        out_hit->py = h.point.y;
        out_hit->pz = h.point.z;
        out_hit->nx = h.normal.x;
        out_hit->ny = h.normal.y;
        out_hit->nz = h.normal.z;
    }
    return 1;
}

int cb_physics_3d_sphere_overlap(void* user,
                                 float cx, float cy, float cz,
                                 float radius,
                                 uint32_t layer_mask,
                                 uint32_t* out_body_id) {
    if (out_body_id) {
        *out_body_id = geai::physics3d::kInvalidBody;
    }
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(cx) || !finite_f32(cy) || !finite_f32(cz) ||
        !finite_f32(radius) || radius < 0.0f) {
        record_anomaly(buf, "physics_3d_sphere_overlap", "invalid or non-finite arguments");
        set_host_error(buf, "physics_3d_sphere_overlap: invalid or non-finite arguments");
        return 0;
    }
    clear_host_error(buf);
    if (buf->physics_3d.capacity() == 0u || buf->physics_3d.active_count() == 0u) {
        return 0;
    }
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    const f32 r2 = radius * radius;
    const u32 cap = buf->physics_3d.capacity();
    for (u32 id = 0u; id < cap; ++id) {
        if (!buf->physics_3d.is_active(id)) {
            continue;
        }
        if (id < buf->physics_3d_layers.size() && (buf->physics_3d_layers[id] & mask) == 0u) {
            continue;
        }
        bool overlaps = false;
        const HostBodyMeta meta = (id < buf->physics_3d_bodies.size())
                                      ? buf->physics_3d_bodies[id]
                                      : HostBodyMeta{};
        if (meta.shape == geai::physics3d::ShapeType::Sphere) {
            const geai::physics3d::Vec3 pos = buf->physics_3d.position(id);
            const f32 ddx = pos.x - cx;
            const f32 ddy = pos.y - cy;
            const f32 ddz = pos.z - cz;
            const f32 rs = radius + meta.radius;
            overlaps = (ddx * ddx + ddy * ddy + ddz * ddz <= rs * rs);
        } else if (meta.shape == geai::physics3d::ShapeType::Capsule) {
            const geai::physics3d::Vec3 pos = buf->physics_3d.position(id);
            const f32 seg_y = std::clamp(cy, pos.y - meta.half_height, pos.y + meta.half_height);
            const f32 ddx = pos.x - cx;
            const f32 ddy = seg_y - cy;
            const f32 ddz = pos.z - cz;
            const f32 rs = radius + meta.radius;
            overlaps = (ddx * ddx + ddy * ddy + ddz * ddz <= rs * rs);
        } else {
            const geai::physics3d::AABB3 box = buf->physics_3d.body_aabb(id);
            const f32 px = std::clamp(cx, box.min.x, box.max.x);
            const f32 py = std::clamp(cy, box.min.y, box.max.y);
            const f32 pz = std::clamp(cz, box.min.z, box.max.z);
            const f32 ddx = px - cx;
            const f32 ddy = py - cy;
            const f32 ddz = pz - cz;
            overlaps = (ddx * ddx + ddy * ddy + ddz * ddz <= r2);
        }
        if (overlaps) {
            if (out_body_id) {
                *out_body_id = id;
            }
            return 1;
        }
    }
    return 0;
}

// ============================================================================
// 3D Character Controller (Move & Slide with Auto Step-Up)
// ============================================================================

int cb_character_3d_move_and_slide(void* user,
                                   float x, float y, float z,
                                   float vx, float vy, float vz,
                                   float radius, float half_height,
                                   float dt, float gravity_y, float step_height,
                                   uint32_t layer_mask,
                                   GeaiCharMoveResult3D* out_res) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!out_res) {
        set_host_error(buf, "character_3d_move_and_slide: null out_res");
        return 0;
    }
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z) ||
        !finite_f32(vx) || !finite_f32(vy) || !finite_f32(vz) ||
        !finite_f32(radius) || !finite_f32(half_height) ||
        !finite_f32(dt) || !finite_f32(gravity_y) || !finite_f32(step_height) ||
        radius <= 0.0f || half_height < 0.0f || dt <= 0.0f || step_height < 0.0f) {
        record_anomaly(buf, "character_3d_move_and_slide", "invalid or non-finite arguments");
        set_host_error(buf, "character_3d_move_and_slide: invalid or non-finite arguments");
        return 0;
    }

    *out_res = GeaiCharMoveResult3D{};
    out_res->hit_body_id = geai::physics3d::kInvalidBody;

    vy += gravity_y * dt;

    f32 px = x;
    f32 py = y;
    f32 pz = z;
    const f32 char_hy = half_height + radius;
    const u32 mask = (layer_mask == 0u) ? 0xFFFFFFFFu : layer_mask;
    constexpr f32 kSkinEps = 1e-4f;

    const u32 cap = buf->physics_3d.capacity();
    const bool has_world = (cap > 0u && buf->physics_3d.active_count() > 0u);

    auto find_first_overlap = [&](f32 tx, f32 ty, f32 tz, u32& out_id, geai::physics3d::AABB3& out_box) -> bool {
        if (!has_world) {
            return false;
        }
        for (u32 id = 0u; id < cap; ++id) {
            if (!buf->physics_3d.is_active(id)) {
                continue;
            }
            if (id < buf->physics_3d_layers.size() && (buf->physics_3d_layers[id] & mask) == 0u) {
                continue;
            }
            const geai::physics3d::AABB3 box = buf->physics_3d.body_aabb(id);
            if (tx > box.min.x - radius && tx < box.max.x + radius &&
                ty > box.min.y - char_hy && ty < box.max.y + char_hy &&
                tz > box.min.z - radius && tz < box.max.z + radius) {
                out_id = id;
                out_box = box;
                return true;
            }
        }
        return false;
    };

    // Resolve horizontal X movement with optional step-up and wall slide
    {
        const f32 next_x = px + vx * dt;
        u32 hit_id = geai::physics3d::kInvalidBody;
        geai::physics3d::AABB3 hit_box{};
        if (vx != 0.0f && find_first_overlap(next_x, py, pz, hit_id, hit_box)) {
            bool stepped = false;
            if (step_height > 0.0f && vy <= 0.0f) {
                const f32 foot_y = py - char_hy;
                const f32 obs_top = hit_box.max.y;
                if (obs_top > foot_y && obs_top <= foot_y + step_height) {
                    const f32 step_y = obs_top + char_hy + kSkinEps;
                    u32 blk_id = geai::physics3d::kInvalidBody;
                    geai::physics3d::AABB3 blk_box{};
                    if (!find_first_overlap(next_x, step_y, pz, blk_id, blk_box)) {
                        px = next_x;
                        py = step_y;
                        vy = 0.0f;
                        out_res->grounded = 1u;
                        out_res->hit_body_id = hit_id;
                        stepped = true;
                    }
                }
            }
            if (!stepped) {
                if (vx > 0.0f) {
                    px = std::min(next_x, hit_box.min.x - radius - kSkinEps);
                } else {
                    px = std::max(next_x, hit_box.max.x + radius + kSkinEps);
                }
                vx = 0.0f;
                out_res->hit_wall = 1u;
                out_res->hit_body_id = hit_id;
            }
        } else {
            px = next_x;
        }
    }

    // Resolve horizontal Z movement with optional step-up and wall slide
    {
        const f32 next_z = pz + vz * dt;
        u32 hit_id = geai::physics3d::kInvalidBody;
        geai::physics3d::AABB3 hit_box{};
        if (vz != 0.0f && find_first_overlap(px, py, next_z, hit_id, hit_box)) {
            bool stepped = false;
            if (step_height > 0.0f && vy <= 0.0f) {
                const f32 foot_y = py - char_hy;
                const f32 obs_top = hit_box.max.y;
                if (obs_top > foot_y && obs_top <= foot_y + step_height) {
                    const f32 step_y = obs_top + char_hy + kSkinEps;
                    u32 blk_id = geai::physics3d::kInvalidBody;
                    geai::physics3d::AABB3 blk_box{};
                    if (!find_first_overlap(px, step_y, next_z, blk_id, blk_box)) {
                        pz = next_z;
                        py = step_y;
                        vy = 0.0f;
                        out_res->grounded = 1u;
                        out_res->hit_body_id = hit_id;
                        stepped = true;
                    }
                }
            }
            if (!stepped) {
                if (vz > 0.0f) {
                    pz = std::min(next_z, hit_box.min.z - radius - kSkinEps);
                } else {
                    pz = std::max(next_z, hit_box.max.z + radius + kSkinEps);
                }
                vz = 0.0f;
                out_res->hit_wall = 1u;
                out_res->hit_body_id = hit_id;
            }
        } else {
            pz = next_z;
        }
    }

    // Resolve vertical Y movement (floor / ceiling)
    {
        const f32 next_y = py + vy * dt;
        if (has_world) {
            bool hit_vert = false;
            f32 resolved_y = next_y;
            u32 best_id = geai::physics3d::kInvalidBody;

            for (u32 id = 0u; id < cap; ++id) {
                if (!buf->physics_3d.is_active(id)) {
                    continue;
                }
                if (id < buf->physics_3d_layers.size() && (buf->physics_3d_layers[id] & mask) == 0u) {
                    continue;
                }
                const geai::physics3d::AABB3 box = buf->physics_3d.body_aabb(id);
                if (px > box.min.x - radius && px < box.max.x + radius &&
                    next_y > box.min.y - char_hy && next_y < box.max.y + char_hy &&
                    pz > box.min.z - radius && pz < box.max.z + radius) {
                    if (vy <= 0.0f) {
                        const f32 top_y = box.max.y + char_hy;
                        if (!hit_vert || top_y > resolved_y) {
                            resolved_y = top_y;
                            best_id = id;
                            hit_vert = true;
                        }
                    } else {
                        const f32 bot_y = box.min.y - char_hy;
                        if (!hit_vert || bot_y < resolved_y) {
                            resolved_y = bot_y;
                            best_id = id;
                            hit_vert = true;
                        }
                    }
                }
            }

            if (hit_vert) {
                py = resolved_y;
                if (vy <= 0.0f) {
                    out_res->grounded = 1u;
                } else {
                    out_res->hit_ceiling = 1u;
                }
                vy = 0.0f;
                out_res->hit_body_id = best_id;
            } else {
                py = next_y;
            }
        } else {
            py = next_y;
        }
    }

    out_res->x = px;
    out_res->y = py;
    out_res->z = pz;
    out_res->vx = vx;
    out_res->vy = vy;
    out_res->vz = vz;
    clear_host_error(buf);
    return 1;
}

// ============================================================================
// 3D Camera Screen-to-Ray Picking
// ============================================================================

int cb_camera_screen_to_ray_3d(void* user,
                               float screen_x, float screen_y,
                               float* out_ox, float* out_oy, float* out_oz,
                               float* out_dx, float* out_dy, float* out_dz) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!frame_buffer->has_camera_3d) {
        set_host_error(frame_buffer, "camera_screen_to_ray_3d: no active 3D camera");
        return 0;
    }
    if (!finite_f32(screen_x) || !finite_f32(screen_y)) {
        record_anomaly(frame_buffer, "camera_screen_to_ray_3d", "non-finite screen coordinates");
        set_host_error(frame_buffer, "camera_screen_to_ray_3d: non-finite screen coordinates");
        return 0;
    }
    const auto& camera = frame_buffer->camera_3d;
    if (!finite_f32(camera.pos.x) || !finite_f32(camera.pos.y) || !finite_f32(camera.pos.z) ||
        !finite_f32(camera.target.x) || !finite_f32(camera.target.y) || !finite_f32(camera.target.z) ||
        !finite_f32(camera.up.x) || !finite_f32(camera.up.y) || !finite_f32(camera.up.z) ||
        !finite_f32(camera.fov_deg)) {
        record_anomaly(frame_buffer, "camera_screen_to_ray_3d", "non-finite camera parameters");
        set_host_error(frame_buffer, "camera_screen_to_ray_3d: non-finite camera parameters");
        return 0;
    }
    const f32 fb_w = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(frame_buffer->window_info.framebuffer_w)
                         : 640.0f;
    const f32 fb_h = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(frame_buffer->window_info.framebuffer_h)
                         : 360.0f;
    const f32 aspect = (frame_buffer->target_aspect > 0.01f && finite_f32(frame_buffer->target_aspect))
                           ? frame_buffer->target_aspect
                           : (fb_w / fb_h);

    const f32 ndc_x = (screen_x / fb_w) * 2.0f - 1.0f;
    const f32 ndc_y = 1.0f - (screen_y / fb_h) * 2.0f;

    const CameraBasisLH basis = compute_camera_basis_lh(camera);

    const f32 fov_rad = std::clamp(camera.fov_deg, 10.0f, 150.0f) * 3.1415926535f / 180.0f;
    const f32 tan_half = std::tan(fov_rad * 0.5f);
    const f32 view_x = ndc_x * tan_half * aspect;
    const f32 view_y = ndc_y * tan_half;

    f32 ray_dir_x = basis.right.x * view_x + basis.up.x * view_y + basis.forward.x;
    f32 ray_dir_y = basis.right.y * view_x + basis.up.y * view_y + basis.forward.y;
    f32 ray_dir_z = basis.right.z * view_x + basis.up.z * view_y + basis.forward.z;
    const f32 ray_len = std::sqrt(ray_dir_x * ray_dir_x + ray_dir_y * ray_dir_y + ray_dir_z * ray_dir_z);
    if (ray_len <= 1e-6f || !finite_f32(ray_len)) {
        record_anomaly(frame_buffer, "camera_screen_to_ray_3d", "degenerate ray direction");
        set_host_error(frame_buffer, "camera_screen_to_ray_3d: degenerate ray direction");
        return 0;
    }
    const f32 inv_ray_len = 1.0f / ray_len;
    ray_dir_x *= inv_ray_len;
    ray_dir_y *= inv_ray_len;
    ray_dir_z *= inv_ray_len;

    if (out_ox) *out_ox = camera.pos.x;
    if (out_oy) *out_oy = camera.pos.y;
    if (out_oz) *out_oz = camera.pos.z;
    if (out_dx) *out_dx = ray_dir_x;
    if (out_dy) *out_dy = ray_dir_y;
    if (out_dz) *out_dz = ray_dir_z;
    clear_host_error(frame_buffer);
    return 1;
}

int cb_world_to_screen_3d(void* user, float wx, float wy, float wz,
                          float* out_sx, float* out_sy, float* out_ndc_z) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!frame_buffer->has_camera_3d) {
        set_host_error(frame_buffer, "world_to_screen_3d: no active 3D camera");
        return 0;
    }
    if (!finite_f32(wx) || !finite_f32(wy) || !finite_f32(wz)) {
        record_anomaly(frame_buffer, "world_to_screen_3d", "non-finite world coordinates");
        set_host_error(frame_buffer, "world_to_screen_3d: non-finite world coordinates");
        return 0;
    }
    const auto& camera = frame_buffer->camera_3d;
    if (!finite_f32(camera.pos.x) || !finite_f32(camera.pos.y) || !finite_f32(camera.pos.z) ||
        !finite_f32(camera.target.x) || !finite_f32(camera.target.y) || !finite_f32(camera.target.z) ||
        !finite_f32(camera.up.x) || !finite_f32(camera.up.y) || !finite_f32(camera.up.z) ||
        !finite_f32(camera.fov_deg) || !finite_f32(camera.near_z) || !finite_f32(camera.far_z)) {
        record_anomaly(frame_buffer, "world_to_screen_3d", "non-finite camera parameters");
        set_host_error(frame_buffer, "world_to_screen_3d: non-finite camera parameters");
        return 0;
    }
    const f32 fb_w = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(frame_buffer->window_info.framebuffer_w)
                         : 640.0f;
    const f32 fb_h = (frame_buffer->window_info.framebuffer_w > 0u && frame_buffer->window_info.framebuffer_h > 0u)
                         ? static_cast<f32>(frame_buffer->window_info.framebuffer_h)
                         : 360.0f;
    const f32 aspect = (frame_buffer->target_aspect > 0.01f && finite_f32(frame_buffer->target_aspect))
                           ? frame_buffer->target_aspect
                           : (fb_w / fb_h);

    const CameraBasisLH basis = compute_camera_basis_lh(camera);

    const f32 rel_x = wx - camera.pos.x;
    const f32 rel_y = wy - camera.pos.y;
    const f32 rel_z = wz - camera.pos.z;

    const f32 view_x = rel_x * basis.right.x + rel_y * basis.right.y + rel_z * basis.right.z;
    const f32 view_y = rel_x * basis.up.x + rel_y * basis.up.y + rel_z * basis.up.z;
    const f32 view_z = rel_x * basis.forward.x + rel_y * basis.forward.y + rel_z * basis.forward.z;

    const f32 fov_rad = std::clamp(camera.fov_deg, 10.0f, 150.0f) * 3.1415926535f / 180.0f;
    const f32 proj_y = 1.0f / std::tan(fov_rad * 0.5f);
    const f32 proj_x = proj_y / std::max(aspect, 0.1f);
    const f32 near_z = std::max(camera.near_z, 0.01f);
    const f32 far_z = std::max(camera.far_z, near_z + 1.0f);
    const f32 depth_scale = far_z / (far_z - near_z);

    const f32 clip_x = view_x * proj_x;
    const f32 clip_y = view_y * proj_y;
    const f32 clip_z = view_z * depth_scale - near_z * depth_scale;
    const f32 clip_w = view_z;

    if (clip_w <= 1e-5f || !finite_f32(clip_x) || !finite_f32(clip_y) ||
        !finite_f32(clip_z) || !finite_f32(clip_w)) {
        return 0;
    }

    const f32 ndc_x = clip_x / clip_w;
    const f32 ndc_y = clip_y / clip_w;
    const f32 ndc_z = clip_z / clip_w;
    if (ndc_z < 0.0f || ndc_z > 1.0f) {
        return 0;
    }

    if (out_sx) *out_sx = (ndc_x + 1.0f) * 0.5f * fb_w;
    if (out_sy) *out_sy = (1.0f - ndc_y) * 0.5f * fb_h;
    if (out_ndc_z) *out_ndc_z = ndc_z;
    clear_host_error(frame_buffer);
    return 1;
}

// ============================================================================
// 3D NavMesh Callbacks
// ============================================================================

void cb_nav_3d_clear(void* user) {
    if (!user) {
        return;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    buf->nav_3d.clear();
    buf->nav_3d_dirty = false;
}

uint32_t cb_nav_3d_add_poly(void* user, const float* xyz_verts, uint32_t vert_count) {
    if (!user) {
        return 0xFFFFFFFFu;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!xyz_verts || vert_count < 3u || vert_count > 16u) {
        record_anomaly(buf, "nav_3d_add_poly", "invalid vertex buffer or vertex count (3..16)");
        set_host_error(buf, "nav_3d_add_poly: invalid vertex buffer or vertex count (3..16)");
        return 0xFFFFFFFFu;
    }
    std::vector<geai::nav3d::Vec3> verts;
    verts.reserve(vert_count);
    for (uint32_t i = 0u; i < vert_count; ++i) {
        const f32 x = xyz_verts[i * 3u + 0u];
        const f32 y = xyz_verts[i * 3u + 1u];
        const f32 z = xyz_verts[i * 3u + 2u];
        if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z)) {
            record_anomaly(buf, "nav_3d_add_poly", "non-finite vertex coordinate");
            set_host_error(buf, "nav_3d_add_poly: non-finite vertex coordinate");
            return 0xFFFFFFFFu;
        }
        verts.emplace_back(x, y, z);
    }
    const u32 id = buf->nav_3d.add_polygon(std::move(verts));
    buf->nav_3d_dirty = true;
    clear_host_error(buf);
    return id;
}

uint32_t cb_nav_3d_find_path(void* user,
                             float sx, float sy, float sz,
                             float gx, float gy, float gz,
                             float* out_xyz_points, uint32_t max_points) {
    if (!user || !out_xyz_points || max_points == 0u) {
        if (user) {
            set_host_error(static_cast<FrameCaptureBuffer*>(user), "nav_3d_find_path: null output buffer or max_points == 0");
        }
        return 0u;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(sx) || !finite_f32(sy) || !finite_f32(sz) ||
        !finite_f32(gx) || !finite_f32(gy) || !finite_f32(gz)) {
        record_anomaly(buf, "nav_3d_find_path", "non-finite start or goal coordinates");
        set_host_error(buf, "nav_3d_find_path: non-finite start or goal coordinates");
        return 0u;
    }
    clear_host_error(buf);
    if (buf->nav_3d.poly_count() == 0u) {
        return 0u;
    }
    if (buf->nav_3d_dirty) {
        buf->nav_3d.build_adjacency();
        buf->nav_3d_dirty = false;
    }
    std::vector<geai::nav3d::Vec3> waypoints;
    if (!buf->nav_3d.find_path({sx, sy, sz}, {gx, gy, gz}, waypoints)) {
        return 0u;
    }
    const u32 count = static_cast<u32>(std::min<usize>(waypoints.size(), static_cast<usize>(max_points)));
    for (u32 i = 0u; i < count; ++i) {
        out_xyz_points[i * 3u + 0u] = waypoints[i].x;
        out_xyz_points[i * 3u + 1u] = waypoints[i].y;
        out_xyz_points[i * 3u + 2u] = waypoints[i].z;
    }
    return count;
}

// ============================================================================
// ABI v5.3 Two-Bone 3D IK & 3D Physics Forces / Vel / Pos
// ============================================================================

int cb_ik_solve_two_bone_3d(void* user,
                            float root_x, float root_y, float root_z,
                            float mid_x, float mid_y, float mid_z,
                            float end_x, float end_y, float end_z,
                            float target_x, float target_y, float target_z,
                            float pole_x, float pole_y, float pole_z,
                            GeaiTwoBoneIkResult3D* out_result) {
    if (out_result) {
        *out_result = GeaiTwoBoneIkResult3D{};
    }
    if (!user || !out_result) {
        if (user) {
            set_host_error(static_cast<FrameCaptureBuffer*>(user), "ik_solve_two_bone_3d: null out_result");
        }
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(root_x) || !finite_f32(root_y) || !finite_f32(root_z) ||
        !finite_f32(mid_x) || !finite_f32(mid_y) || !finite_f32(mid_z) ||
        !finite_f32(end_x) || !finite_f32(end_y) || !finite_f32(end_z) ||
        !finite_f32(target_x) || !finite_f32(target_y) || !finite_f32(target_z) ||
        !finite_f32(pole_x) || !finite_f32(pole_y) || !finite_f32(pole_z)) {
        record_anomaly(buf, "ik_solve_two_bone_3d", "non-finite IK input coordinates");
        set_host_error(buf, "ik_solve_two_bone_3d: non-finite IK input coordinates");
        return 0;
    }
    const geai::ik::TwoBoneIkResult ik_result = geai::ik::solve_two_bone_ik(
        {root_x, root_y, root_z},
        {mid_x, mid_y, mid_z},
        {end_x, end_y, end_z},
        {target_x, target_y, target_z},
        {pole_x, pole_y, pole_z});
    out_result->mid_x = ik_result.mid_pos.x;
    out_result->mid_y = ik_result.mid_pos.y;
    out_result->mid_z = ik_result.mid_pos.z;
    out_result->end_x = ik_result.end_pos.x;
    out_result->end_y = ik_result.end_pos.y;
    out_result->end_z = ik_result.end_pos.z;
    out_result->root_qx = ik_result.root_rot.x;
    out_result->root_qy = ik_result.root_rot.y;
    out_result->root_qz = ik_result.root_rot.z;
    out_result->root_qw = ik_result.root_rot.w;
    out_result->mid_qx = ik_result.mid_rot.x;
    out_result->mid_qy = ik_result.mid_rot.y;
    out_result->mid_qz = ik_result.mid_rot.z;
    out_result->mid_qw = ik_result.mid_rot.w;
    out_result->reachable = ik_result.reachable ? 1u : 0u;
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_get_body_vel(void* user,
                               uint32_t body_id,
                               float* out_vx, float* out_vy, float* out_vz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_get_body_vel: invalid or inactive body id");
        return 0;
    }
    const geai::physics3d::Vec3 vel = buf->physics_3d.velocity(body_id);
    if (!finite_f32(vel.x) || !finite_f32(vel.y) || !finite_f32(vel.z)) {
        record_anomaly(buf, "physics_3d_get_body_vel", "non-finite body velocity");
        set_host_error(buf, "physics_3d_get_body_vel: non-finite body velocity");
        return 0;
    }
    if (out_vx) *out_vx = vel.x;
    if (out_vy) *out_vy = vel.y;
    if (out_vz) *out_vz = vel.z;
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_set_body_pos(void* user,
                               uint32_t body_id,
                               float x, float y, float z) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z)) {
        record_anomaly(buf, "physics_3d_set_body_pos", "non-finite position");
        set_host_error(buf, "physics_3d_set_body_pos: non-finite position");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_set_body_pos: invalid or inactive body id");
        return 0;
    }
    buf->physics_3d.set_position(body_id, {x, y, z});
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_add_force(void* user,
                            uint32_t body_id,
                            float fx, float fy, float fz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(fx) || !finite_f32(fy) || !finite_f32(fz)) {
        record_anomaly(buf, "physics_3d_add_force", "non-finite force vector");
        set_host_error(buf, "physics_3d_add_force: non-finite force vector");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_add_force: invalid or inactive body id");
        return 0;
    }
    const bool ok = buf->physics_3d.add_force(body_id, fx, fy, fz);
    if (!ok) {
        set_host_error(buf, "physics_3d_add_force: static or invalid body");
        return 0;
    }
    clear_host_error(buf);
    return 1;
}

int cb_physics_3d_add_torque(void* user,
                             uint32_t body_id,
                             float tx, float ty, float tz) {
    if (!user) {
        return 0;
    }
    auto* buf = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(tx) || !finite_f32(ty) || !finite_f32(tz)) {
        record_anomaly(buf, "physics_3d_add_torque", "non-finite torque vector");
        set_host_error(buf, "physics_3d_add_torque: non-finite torque vector");
        return 0;
    }
    if (buf->physics_3d.capacity() == 0u || !buf->physics_3d.is_active(body_id)) {
        set_host_error(buf, "physics_3d_add_torque: invalid or inactive body id");
        return 0;
    }
    const bool ok = buf->physics_3d.add_torque(body_id, tx, ty, tz);
    if (!ok) {
        set_host_error(buf, "physics_3d_add_torque: static or invalid body");
        return 0;
    }
    clear_host_error(buf);
    return 1;
}

// ============================================================================
// ABI v5.4 Terrain Binding, Body Flags (Kinematic/CCD/Gravity), JointEx & Debug Draw
// ============================================================================

int cb_physics_3d_set_terrain(void* user, uint32_t terrain_id) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (terrain_id == 0u) {
        if (frame_buffer->physics_3d.capacity() > 0u) {
            frame_buffer->physics_3d.clear_terrain_heightmap();
        }
        clear_host_error(frame_buffer);
        return 1;
    }
    if (terrain_id > frame_buffer->terrains_3d.size()) {
        record_anomaly(frame_buffer, "physics_3d_set_terrain", "terrain_id out of range");
        set_host_error(frame_buffer, "physics_3d_set_terrain: terrain_id out of range");
        return 0;
    }
    const geai::terrain::TerrainGrid& grid = frame_buffer->terrains_3d[terrain_id - 1u];
    if (!grid.is_valid() || grid.heights().empty()) {
        record_anomaly(frame_buffer, "physics_3d_set_terrain", "terrain grid is invalid or empty");
        set_host_error(frame_buffer, "physics_3d_set_terrain: terrain grid is invalid or empty");
        return 0;
    }
    if (!ensure_physics_3d_initialized(frame_buffer)) {
        set_host_error(frame_buffer, "physics_3d_set_terrain: failed to initialize physics world");
        return 0;
    }
    frame_buffer->physics_3d.set_terrain_heightmap(
        grid.heights().data(), grid.grid_x(), grid.grid_z(), grid.cell_size());
    clear_host_error(frame_buffer);
    return 1;
}

int cb_physics_3d_set_body_flags(void* user,
                                 uint32_t body_id,
                                 uint32_t is_kinematic,
                                 uint32_t enable_ccd,
                                 float gravity_scale) {
    if (!user) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(gravity_scale)) {
        record_anomaly(frame_buffer, "physics_3d_set_body_flags", "non-finite gravity_scale");
        set_host_error(frame_buffer, "physics_3d_set_body_flags: non-finite gravity_scale");
        return 0;
    }
    if (frame_buffer->physics_3d.capacity() == 0u || !frame_buffer->physics_3d.is_active(body_id)) {
        set_host_error(frame_buffer, "physics_3d_set_body_flags: invalid or inactive body id");
        return 0;
    }
    frame_buffer->physics_3d.set_body_flags(
        body_id, is_kinematic != 0u, enable_ccd != 0u, gravity_scale);
    clear_host_error(frame_buffer);
    return 1;
}

uint32_t cb_physics_3d_add_joint_ex(void* user, const GeaiPhysicsJoint3DEx* joint) {
    if (!user) {
        return 0xFFFFFFFFu;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!joint) {
        record_anomaly(frame_buffer, "physics_3d_add_joint_ex", "null joint descriptor");
        set_host_error(frame_buffer, "physics_3d_add_joint_ex: null joint descriptor");
        return 0xFFFFFFFFu;
    }
    if (!finite_f32(joint->anchor_a_x) || !finite_f32(joint->anchor_a_y) || !finite_f32(joint->anchor_a_z) ||
        !finite_f32(joint->anchor_b_x) || !finite_f32(joint->anchor_b_y) || !finite_f32(joint->anchor_b_z) ||
        !finite_f32(joint->axis_x) || !finite_f32(joint->axis_y) || !finite_f32(joint->axis_z) ||
        !finite_f32(joint->min_limit) || !finite_f32(joint->max_limit) ||
        !finite_f32(joint->motor_speed) || !finite_f32(joint->max_motor_force) ||
        !finite_f32(joint->rest_length) || !finite_f32(joint->stiffness) || !finite_f32(joint->damping) ||
        joint->rest_length < 0.0f || joint->stiffness < 0.0f || joint->damping < 0.0f ||
        joint->max_motor_force < 0.0f || joint->kind > 4u) {
        record_anomaly(frame_buffer, "physics_3d_add_joint_ex", "invalid or non-finite extended joint parameters");
        set_host_error(frame_buffer, "physics_3d_add_joint_ex: invalid or non-finite extended joint parameters");
        return 0xFFFFFFFFu;
    }
    if (frame_buffer->physics_3d.capacity() == 0u) {
        set_host_error(frame_buffer, "physics_3d_add_joint_ex: physics world not initialized");
        return 0xFFFFFFFFu;
    }
    geai::physics3d::Joint3D desc{};
    desc.id = 0u;
    desc.body_a = joint->body_a;
    desc.body_b = joint->body_b;
    desc.anchor_a[0] = joint->anchor_a_x;
    desc.anchor_a[1] = joint->anchor_a_y;
    desc.anchor_a[2] = joint->anchor_a_z;
    desc.anchor_b[0] = joint->anchor_b_x;
    desc.anchor_b[1] = joint->anchor_b_y;
    desc.anchor_b[2] = joint->anchor_b_z;
    desc.axis[0] = joint->axis_x;
    desc.axis[1] = joint->axis_y;
    desc.axis[2] = joint->axis_z;
    desc.min_limit = joint->min_limit;
    desc.max_limit = joint->max_limit;
    desc.motor_speed = joint->motor_speed;
    desc.max_motor_force = joint->max_motor_force;
    desc.rest_length = joint->rest_length;
    desc.stiffness = joint->stiffness;
    desc.damping = joint->damping;
    desc.kind = joint->kind;
    desc.active = 1u;
    const u32 joint_id = frame_buffer->physics_3d.add_joint(desc);
    if (joint_id == 0u || joint_id == 0xFFFFFFFFu) {
        set_host_error(frame_buffer, "physics_3d_add_joint_ex: joint limit reached or invalid body ids");
    } else {
        clear_host_error(frame_buffer);
    }
    return joint_id;
}

void cb_physics_3d_debug_draw(void* user, uint32_t enabled) {
    if (!user) {
        return;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    frame_buffer->physics_3d_debug_draw = (enabled != 0u);
}

// ============================================================================
// ABI v5.5 4-Wheel Raycast Vehicle3D & FABRIK Multi-Bone IK Callbacks
// ============================================================================

namespace {

void fill_vehicle_state(const geai::vehicle::VehicleBody& body, GeaiVehicleState3D* out_state) noexcept {
    if (!out_state) {
        return;
    }
    out_state->x = body.pos.x;
    out_state->y = body.pos.y;
    out_state->z = body.pos.z;
    out_state->vx = body.vel.x;
    out_state->vy = body.vel.y;
    out_state->vz = body.vel.z;
    out_state->yaw = body.yaw;
    out_state->pitch = body.pitch;
    out_state->roll = body.roll;
    out_state->speed_mps = body.speed_mps;
    out_state->rpm = body.rpm;
    out_state->gear = body.gear;
    out_state->slip_angle_rad = body.slip_angle_rad;
    out_state->nitro_remaining = body.nitro_remaining;
    for (usize i = 0u; i < 4u; ++i) {
        out_state->wheel_compression[i] = body.wheel_compression[i];
    }
    out_state->wheels_grounded = body.wheels_grounded;
}

}  // namespace

uint32_t cb_vehicle_3d_create(void* user,
                              const GeaiVehicleConfig3D* cfg,
                              float start_x, float start_y, float start_z,
                              float start_yaw) {
    if (!user) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (!finite_f32(start_x) || !finite_f32(start_y) || !finite_f32(start_z) || !finite_f32(start_yaw)) {
        record_anomaly(frame_buffer, "vehicle_3d_create", "non-finite start pose");
        set_host_error(frame_buffer, "vehicle_3d_create: non-finite start pose");
        return 0u;
    }

    u32 slot_idx = 0xFFFFFFFFu;
    for (u32 i = 0u; i < static_cast<u32>(frame_buffer->vehicles_3d.size()); ++i) {
        if (!frame_buffer->vehicles_3d[i].active) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == 0xFFFFFFFFu) {
        if (frame_buffer->vehicles_3d.size() >= kMaxVehicles3D) {
            set_host_error(frame_buffer, "vehicle_3d_create: vehicle slot limit (32) reached");
            return 0u;
        }
        slot_idx = static_cast<u32>(frame_buffer->vehicles_3d.size());
        frame_buffer->vehicles_3d.emplace_back();
    }

    geai::vehicle::VehicleConfig vcfg{};
    if (cfg != nullptr) {
        auto apply_pos = [](f32 src, f32& dst) noexcept {
            if (std::isfinite(src) && src > 0.0f) {
                dst = src;
            }
        };
        apply_pos(cfg->mass, vcfg.mass);
        apply_pos(cfg->wheelbase, vcfg.wheelbase);
        apply_pos(cfg->track_width, vcfg.track_width);
        apply_pos(cfg->max_engine_force, vcfg.max_engine_force);
        apply_pos(cfg->brake_force, vcfg.brake_force);
        apply_pos(cfg->max_steer_rad, vcfg.max_steer_rad);
        apply_pos(cfg->drag_coeff, vcfg.drag_coeff);
        apply_pos(cfg->downforce_coeff, vcfg.downforce_coeff);
        apply_pos(cfg->lateral_grip, vcfg.lateral_grip);
        apply_pos(cfg->drift_grip, vcfg.drift_grip);
        apply_pos(cfg->suspension_rest, vcfg.suspension_rest);
        apply_pos(cfg->suspension_stiffness, vcfg.suspension_stiffness);
        apply_pos(cfg->suspension_damping, vcfg.suspension_damping);
        apply_pos(cfg->redline_rpm, vcfg.redline_rpm);
        apply_pos(cfg->nitro_force, vcfg.nitro_force);
        apply_pos(cfg->nitro_capacity, vcfg.nitro_capacity);
    }

    Vehicle3DSlot slot{};
    slot.active = true;
    slot.body = geai::vehicle::VehicleBody(vcfg);
    slot.body.reset({start_x, start_y, start_z}, start_yaw);
    frame_buffer->vehicles_3d[slot_idx] = slot;
    clear_host_error(frame_buffer);
    return slot_idx + 1u;
}

int cb_vehicle_3d_step(void* user,
                       uint32_t vehicle_id,
                       const GeaiVehicleInput3D* input,
                       float dt,
                       uint32_t terrain_id,
                       GeaiVehicleState3D* out_state) {
    if (!user || vehicle_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (vehicle_id > frame_buffer->vehicles_3d.size() || !frame_buffer->vehicles_3d[vehicle_id - 1u].active) {
        set_host_error(frame_buffer, "vehicle_3d_step: invalid or inactive vehicle_id");
        return 0;
    }
    if (!finite_f32(dt) || dt < 0.0f) {
        record_anomaly(frame_buffer, "vehicle_3d_step", "invalid or non-finite dt");
        set_host_error(frame_buffer, "vehicle_3d_step: invalid or non-finite dt");
        return 0;
    }

    geai::vehicle::VehicleInput vin{};
    if (input != nullptr) {
        if (!finite_f32(input->throttle) || !finite_f32(input->steer) || !finite_f32(input->brake)) {
            record_anomaly(frame_buffer, "vehicle_3d_step", "non-finite vehicle input");
            set_host_error(frame_buffer, "vehicle_3d_step: non-finite vehicle input");
            return 0;
        }
        vin.throttle = input->throttle;
        vin.steer = input->steer;
        vin.brake = input->brake;
        vin.handbrake = (input->handbrake != 0u);
        vin.nitro = (input->nitro != 0u);
    }

    auto& body = frame_buffer->vehicles_3d[vehicle_id - 1u].body;
    if (terrain_id != 0u && terrain_id <= frame_buffer->terrains_3d.size()) {
        const geai::terrain::TerrainGrid& grid = frame_buffer->terrains_3d[terrain_id - 1u];
        if (grid.is_valid()) {
            body.step(vin, dt, [&grid](f32 wx, f32 wz) noexcept -> f32 {
                return grid.sample_height(wx, wz);
            });
        } else {
            body.step(vin, dt);
        }
    } else {
        body.step(vin, dt);
    }

    fill_vehicle_state(body, out_state);
    clear_host_error(frame_buffer);
    return 1;
}

int cb_vehicle_3d_get_state(void* user, uint32_t vehicle_id, GeaiVehicleState3D* out_state) {
    if (!user || vehicle_id == 0u || !out_state) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (vehicle_id > frame_buffer->vehicles_3d.size() || !frame_buffer->vehicles_3d[vehicle_id - 1u].active) {
        set_host_error(frame_buffer, "vehicle_3d_get_state: invalid or inactive vehicle_id");
        return 0;
    }
    fill_vehicle_state(frame_buffer->vehicles_3d[vehicle_id - 1u].body, out_state);
    clear_host_error(frame_buffer);
    return 1;
}

int cb_vehicle_3d_destroy(void* user, uint32_t vehicle_id) {
    if (!user || vehicle_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (vehicle_id > frame_buffer->vehicles_3d.size() || !frame_buffer->vehicles_3d[vehicle_id - 1u].active) {
        return 0;
    }
    frame_buffer->vehicles_3d[vehicle_id - 1u] = Vehicle3DSlot{};
    return 1;
}

int cb_ik_solve_fabrik_3d(void* user,
                          float* io_xyz_joints,
                          uint32_t joint_count,
                          float target_x, float target_y, float target_z,
                          uint32_t max_iters,
                          float tolerance) {
    if (!user || !io_xyz_joints) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (joint_count < 2u || joint_count > geai::ik::FabrikChain::kMaxJoints) {
        record_anomaly(frame_buffer, "ik_solve_fabrik_3d", "joint_count out of range [2..32]");
        set_host_error(frame_buffer, "ik_solve_fabrik_3d: joint_count out of range [2..32]");
        return 0;
    }
    if (!finite_f32(target_x) || !finite_f32(target_y) || !finite_f32(target_z)) {
        record_anomaly(frame_buffer, "ik_solve_fabrik_3d", "non-finite FABRIK target");
        set_host_error(frame_buffer, "ik_solve_fabrik_3d: non-finite target");
        return 0;
    }

    geai::ik::Vec3 positions[geai::ik::FabrikChain::kMaxJoints]{};
    for (u32 i = 0u; i < joint_count; ++i) {
        const f32 x = io_xyz_joints[i * 3u + 0u];
        const f32 y = io_xyz_joints[i * 3u + 1u];
        const f32 z = io_xyz_joints[i * 3u + 2u];
        if (!finite_f32(x) || !finite_f32(y) || !finite_f32(z)) {
            record_anomaly(frame_buffer, "ik_solve_fabrik_3d", "non-finite joint coordinate");
            set_host_error(frame_buffer, "ik_solve_fabrik_3d: non-finite joint coordinate");
            return 0;
        }
        positions[i] = {x, y, z};
    }

    geai::ik::FabrikChain chain{};
    if (!chain.init(positions, joint_count)) {
        set_host_error(frame_buffer, "ik_solve_fabrik_3d: degenerate segment lengths");
        return 0;
    }
    const u32 iters = (max_iters > 0u) ? max_iters : 16u;
    const f32 tol = (finite_f32(tolerance) && tolerance > 0.0f) ? tolerance : 1e-3f;
    (void)chain.solve({target_x, target_y, target_z}, iters, tol);

    for (u32 i = 0u; i < joint_count; ++i) {
        io_xyz_joints[i * 3u + 0u] = chain.joints[i].x;
        io_xyz_joints[i * 3u + 1u] = chain.joints[i].y;
        io_xyz_joints[i * 3u + 2u] = chain.joints[i].z;
    }
    clear_host_error(frame_buffer);
    return 1;
}

// ============================================================================
// ABI v5.6 Verlet Cloth / Rope / Chain 3D Callbacks
// ============================================================================

uint32_t cb_verlet_chain_3d_create(void* user,
                                   const float* xyz_nodes,
                                   uint32_t node_count,
                                   float gravity_y,
                                   float damping,
                                   uint32_t iterations) {
    if (!user || !xyz_nodes) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (node_count < 2u || node_count > geai::joints::VerletChainT<128u>::kMaxNodes) {
        record_anomaly(frame_buffer, "verlet_chain_3d_create", "node_count out of range [2..128]");
        set_host_error(frame_buffer, "verlet_chain_3d_create: node_count out of range [2..128]");
        return 0u;
    }
    if (!finite_f32(gravity_y) || !finite_f32(damping)) {
        record_anomaly(frame_buffer, "verlet_chain_3d_create", "non-finite gravity_y or damping");
        set_host_error(frame_buffer, "verlet_chain_3d_create: non-finite gravity_y or damping");
        return 0u;
    }
    for (u32 i = 0u; i < node_count * 3u; ++i) {
        if (!finite_f32(xyz_nodes[i])) {
            record_anomaly(frame_buffer, "verlet_chain_3d_create", "non-finite node coordinate");
            set_host_error(frame_buffer, "verlet_chain_3d_create: non-finite node coordinate");
            return 0u;
        }
    }

    u32 slot_idx = 0xFFFFFFFFu;
    for (u32 i = 0u; i < static_cast<u32>(frame_buffer->verlet_chains_3d.size()); ++i) {
        if (!frame_buffer->verlet_chains_3d[i].active) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == 0xFFFFFFFFu) {
        if (frame_buffer->verlet_chains_3d.size() >= kMaxVerletChains3D) {
            set_host_error(frame_buffer, "verlet_chain_3d_create: chain limit (32) reached");
            return 0u;
        }
        slot_idx = static_cast<u32>(frame_buffer->verlet_chains_3d.size());
        frame_buffer->verlet_chains_3d.emplace_back();
    }

    const geai::gpu::Vec3 start_pos{xyz_nodes[0], xyz_nodes[1], xyz_nodes[2]};
    const geai::gpu::Vec3 next_pos{xyz_nodes[3], xyz_nodes[4], xyz_nodes[5]};
    const f32 dx = next_pos.x - start_pos.x;
    const f32 dy = next_pos.y - start_pos.y;
    const f32 dz = next_pos.z - start_pos.z;
    const f32 seg_len_raw = std::sqrt(dx * dx + dy * dy + dz * dz);
    const f32 seg_len = (seg_len_raw > 1e-4f) ? seg_len_raw : 0.25f;
    const geai::gpu::Vec3 dir = (seg_len_raw > 1e-4f)
                                    ? geai::gpu::Vec3{dx / seg_len_raw, dy / seg_len_raw, dz / seg_len_raw}
                                    : geai::gpu::Vec3{0.0f, -1.0f, 0.0f};

    VerletChain3DSlot slot{};
    slot.active = true;
    if (!slot.chain.init(node_count, start_pos, dir, seg_len, false, false)) {
        set_host_error(frame_buffer, "verlet_chain_3d_create: chain initialization failed");
        return 0u;
    }
    for (u32 i = 0u; i < node_count; ++i) {
        slot.chain.set_node_position(
            i, {xyz_nodes[i * 3u + 0u], xyz_nodes[i * 3u + 1u], xyz_nodes[i * 3u + 2u]}, true);
    }
    slot.chain.gravity = {0.0f, gravity_y, 0.0f};
    slot.chain.damping = std::clamp(damping, 0.0f, 1.0f);
    slot.chain.constraint_iterations = (iterations > 0u) ? std::min<u32>(iterations, 64u) : 8u;
    frame_buffer->verlet_chains_3d[slot_idx] = slot;
    clear_host_error(frame_buffer);
    return slot_idx + 1u;
}

int cb_verlet_chain_3d_set_pin(void* user,
                               uint32_t chain_id,
                               uint32_t node_index,
                               uint32_t pinned,
                               float x, float y, float z) {
    if (!user || chain_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (chain_id > frame_buffer->verlet_chains_3d.size() ||
        !frame_buffer->verlet_chains_3d[chain_id - 1u].active) {
        set_host_error(frame_buffer, "verlet_chain_3d_set_pin: invalid or inactive chain_id");
        return 0;
    }
    auto& chain = frame_buffer->verlet_chains_3d[chain_id - 1u].chain;
    if (node_index >= chain.node_count) {
        set_host_error(frame_buffer, "verlet_chain_3d_set_pin: node_index out of range");
        return 0;
    }
    if (pinned != 0u && (!finite_f32(x) || !finite_f32(y) || !finite_f32(z))) {
        record_anomaly(frame_buffer, "verlet_chain_3d_set_pin", "non-finite pin position");
        return 0;
    }
    chain.set_pinned(node_index, pinned != 0u);
    if (pinned != 0u) {
        chain.set_node_position(node_index, {x, y, z}, true);
    }
    clear_host_error(frame_buffer);
    return 1;
}

int cb_verlet_chain_3d_step(void* user,
                            uint32_t chain_id,
                            float dt,
                            float* out_xyz_nodes,
                            uint32_t max_nodes) {
    if (!user || chain_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (chain_id > frame_buffer->verlet_chains_3d.size() ||
        !frame_buffer->verlet_chains_3d[chain_id - 1u].active) {
        set_host_error(frame_buffer, "verlet_chain_3d_step: invalid or inactive chain_id");
        return 0;
    }
    if (!finite_f32(dt) || dt < 0.0f) {
        record_anomaly(frame_buffer, "verlet_chain_3d_step", "invalid or non-finite dt");
        return 0;
    }
    auto& chain = frame_buffer->verlet_chains_3d[chain_id - 1u].chain;
    chain.step(dt);
    if (out_xyz_nodes != nullptr && max_nodes > 0u) {
        const u32 count = std::min<u32>(max_nodes, static_cast<u32>(chain.node_count));
        for (u32 i = 0u; i < count; ++i) {
            out_xyz_nodes[i * 3u + 0u] = chain.nodes[i].pos.x;
            out_xyz_nodes[i * 3u + 1u] = chain.nodes[i].pos.y;
            out_xyz_nodes[i * 3u + 2u] = chain.nodes[i].pos.z;
        }
    }
    clear_host_error(frame_buffer);
    return 1;
}

int cb_verlet_chain_3d_destroy(void* user, uint32_t chain_id) {
    if (!user || chain_id == 0u) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    if (chain_id > frame_buffer->verlet_chains_3d.size() ||
        !frame_buffer->verlet_chains_3d[chain_id - 1u].active) {
        return 0;
    }
    frame_buffer->verlet_chains_3d[chain_id - 1u] = VerletChain3DSlot{};
    return 1;
}

// ============================================================================
// ABI v5.6 Non-Blocking UDP Peer Socket & Deterministic Rollback Netcode
// ============================================================================

uint32_t cb_net_udp_bind(void* user, uint16_t port) {
    if (!user) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    for (u32 i = 0u; i < kMaxUdpSockets; ++i) {
        if (!frame_buffer->udp_sockets[i].active) {
            if (!frame_buffer->udp_sockets[i].socket.bind(port, true)) {
                set_host_error(frame_buffer, "net_udp_bind: failed to bind UDP socket");
                return 0u;
            }
            frame_buffer->udp_sockets[i].active = true;
            clear_host_error(frame_buffer);
            return i + 1u;
        }
    }
    set_host_error(frame_buffer, "net_udp_bind: UDP socket limit (16) reached");
    return 0u;
}

int cb_net_udp_send(void* user,
                    uint32_t socket_id,
                    const char* ipv4,
                    uint16_t port,
                    uint8_t msg_type,
                    uint32_t seq,
                    const void* payload,
                    uint32_t payload_bytes) {
    if (!user || socket_id == 0u || socket_id > kMaxUdpSockets) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    UdpSocketSlot& slot = frame_buffer->udp_sockets[socket_id - 1u];
    if (!slot.active || !slot.socket.is_open()) {
        set_host_error(frame_buffer, "net_udp_send: invalid or closed socket_id");
        return 0;
    }
    if (payload_bytes > 0u && payload == nullptr) {
        set_host_error(frame_buffer, "net_udp_send: null payload with non-zero size");
        return 0;
    }
    if (payload_bytes > geai::net::udp::kMaxPayloadBytes) {
        set_host_error(frame_buffer, "net_udp_send: payload exceeds max UDP payload size");
        return 0;
    }

    geai::net::udp::UdpEndpoint endpoint = geai::net::udp::UdpEndpoint::loopback(port);
    if (ipv4 != nullptr && ipv4[0] != '\0') {
        const auto parsed = geai::net::udp::UdpEndpoint::parse_ipv4(ipv4);
        if (!parsed.has_value()) {
            set_host_error(frame_buffer, "net_udp_send: invalid IPv4 address");
            return 0;
        }
        endpoint.ipv4_host_order = *parsed;
    }

    const std::span<const u8> payload_span =
        (payload_bytes > 0u)
            ? std::span<const u8>(static_cast<const u8*>(payload), payload_bytes)
            : std::span<const u8>{};
    const bool ok = slot.socket.send_packet(
        endpoint, seq, 0u, static_cast<u16>(msg_type), payload_span);
    if (ok) {
        clear_host_error(frame_buffer);
        return 1;
    }
    set_host_error(frame_buffer, "net_udp_send: sendto failed");
    return 0;
}

int cb_net_udp_recv(void* user,
                    uint32_t socket_id,
                    GeaiNetPacketOut* out_packet,
                    void* out_payload,
                    uint32_t max_payload_bytes) {
    if (!user || socket_id == 0u || socket_id > kMaxUdpSockets) {
        return -1;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    UdpSocketSlot& slot = frame_buffer->udp_sockets[socket_id - 1u];
    if (!slot.active || !slot.socket.is_open()) {
        return -1;
    }

    geai::net::udp::UdpEndpoint from{};
    geai::net::udp::PacketHeader hdr{};
    std::vector<u8> payload_vec;
    if (!slot.socket.recv_packet(from, hdr, payload_vec)) {
        return 0;
    }
    if (out_packet != nullptr) {
        out_packet->sender_ipv4 = from.ipv4_host_order;
        out_packet->sender_port = from.port;
        out_packet->msg_type = static_cast<u8>(hdr.flags & 0xFFu);
        out_packet->reserved = 0u;
        out_packet->seq = hdr.seq;
        out_packet->payload_bytes = static_cast<u32>(payload_vec.size());
    }
    if (out_payload != nullptr && max_payload_bytes > 0u && !payload_vec.empty()) {
        const usize copy_len = std::min<usize>(max_payload_bytes, payload_vec.size());
        std::memcpy(out_payload, payload_vec.data(), copy_len);
    }
    return 1;
}

int cb_net_udp_close(void* user, uint32_t socket_id) {
    if (!user || socket_id == 0u || socket_id > kMaxUdpSockets) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    UdpSocketSlot& slot = frame_buffer->udp_sockets[socket_id - 1u];
    if (!slot.active) {
        return 0;
    }
    slot.socket.close();
    slot.active = false;
    return 1;
}

uint32_t cb_net_rollback_create(void* user,
                                uint32_t player_count,
                                uint32_t input_delay,
                                uint32_t max_rollback_frames) {
    if (!user) {
        return 0u;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    for (u32 i = 0u; i < kMaxRollbackSessions; ++i) {
        RollbackSessionSlot& slot = frame_buffer->rollback_sessions[i];
        if (!slot.active) {
            geai::netcode::RollbackConfig cfg{};
            cfg.player_count = player_count;
            cfg.input_delay = input_delay;
            cfg.max_rollback_frames = max_rollback_frames;

            slot.sim_hash = kFnv1aOffsetBasis64;
            slot.sim_ticks = 0u;
            slot.session = std::make_unique<geai::netcode::RollbackSession>(
                cfg,
                [&slot](std::vector<u8>& out_payload) {
                    out_payload.resize(sizeof(u64) + sizeof(u32));
                    std::memcpy(out_payload.data(), &slot.sim_hash, sizeof(u64));
                    std::memcpy(out_payload.data() + sizeof(u64), &slot.sim_ticks, sizeof(u32));
                },
                [&slot](const std::vector<u8>& payload) {
                    if (payload.size() >= sizeof(u64) + sizeof(u32)) {
                        std::memcpy(&slot.sim_hash, payload.data(), sizeof(u64));
                        std::memcpy(&slot.sim_ticks, payload.data() + sizeof(u64), sizeof(u32));
                    }
                },
                [&slot](u32 frame, const std::vector<geai::netcode::NetInputFrame>& inputs) {
                    u64 h = slot.sim_hash ^ static_cast<u64>(frame);
                    for (const auto& inp : inputs) {
                        h = (h ^ static_cast<u64>(inp.buttons_mask)) * kFnv1aPrime64;
                        h = (h ^ static_cast<u64>(static_cast<u16>(inp.axis_x))) * kFnv1aPrime64;
                        h = (h ^ static_cast<u64>(static_cast<u16>(inp.axis_y))) * kFnv1aPrime64;
                    }
                    slot.sim_hash = h;
                    ++slot.sim_ticks;
                });
            slot.active = true;
            clear_host_error(frame_buffer);
            return i + 1u;
        }
    }
    set_host_error(frame_buffer, "net_rollback_create: session limit (8) reached");
    return 0u;
}

int cb_net_rollback_submit_input(void* user,
                                 uint32_t session_id,
                                 uint32_t frame,
                                 uint32_t player_id,
                                 uint32_t buttons_mask,
                                 float axis_x,
                                 float axis_y,
                                 uint32_t is_remote) {
    if (!user || session_id == 0u || session_id > kMaxRollbackSessions) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    RollbackSessionSlot& slot = frame_buffer->rollback_sessions[session_id - 1u];
    if (!slot.active || !slot.session) {
        set_host_error(frame_buffer, "net_rollback_submit_input: invalid or inactive session_id");
        return 0;
    }
    if (!finite_f32(axis_x) || !finite_f32(axis_y)) {
        record_anomaly(frame_buffer, "net_rollback_submit_input", "non-finite axis input");
        return 0;
    }
    if (player_id >= slot.session->config().player_count) {
        set_host_error(frame_buffer, "net_rollback_submit_input: player_id out of range");
        return 0;
    }
    geai::netcode::NetInputFrame inp{};
    inp.frame = frame;
    inp.player_id = player_id;
    inp.buttons_mask = buttons_mask;
    inp.axis_x = static_cast<i16>(std::lround(std::clamp(axis_x, -1.0f, 1.0f) * 32767.0f));
    inp.axis_y = static_cast<i16>(std::lround(std::clamp(axis_y, -1.0f, 1.0f) * 32767.0f));

    if (is_remote == 0u) {
        (void)slot.session->submit_local_input(player_id, inp);
    } else {
        (void)slot.session->receive_remote_input(inp);
    }
    clear_host_error(frame_buffer);
    return 1;
}

int cb_net_rollback_step(void* user,
                         uint32_t session_id,
                         uint32_t* out_frame,
                         uint32_t* out_rollbacks,
                         uint32_t* out_desyncs) {
    if (!user || session_id == 0u || session_id > kMaxRollbackSessions) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    RollbackSessionSlot& slot = frame_buffer->rollback_sessions[session_id - 1u];
    if (!slot.active || !slot.session) {
        set_host_error(frame_buffer, "net_rollback_step: invalid or inactive session_id");
        return 0;
    }
    slot.session->step_frame();
    if (out_frame != nullptr) {
        *out_frame = slot.session->current_frame();
    }
    if (out_rollbacks != nullptr) {
        *out_rollbacks = static_cast<u32>(slot.session->rollback_count());
    }
    if (out_desyncs != nullptr) {
        *out_desyncs = static_cast<u32>(slot.session->desync_count());
    }
    clear_host_error(frame_buffer);
    return 1;
}

int cb_net_rollback_destroy(void* user, uint32_t session_id) {
    if (!user || session_id == 0u || session_id > kMaxRollbackSessions) {
        return 0;
    }
    auto* frame_buffer = static_cast<FrameCaptureBuffer*>(user);
    RollbackSessionSlot& slot = frame_buffer->rollback_sessions[session_id - 1u];
    if (!slot.active) {
        return 0;
    }
    slot.session.reset();
    slot.sim_hash = kFnv1aOffsetBasis64;
    slot.sim_ticks = 0u;
    slot.active = false;
    return 1;
}

}  // namespace geai::agent
