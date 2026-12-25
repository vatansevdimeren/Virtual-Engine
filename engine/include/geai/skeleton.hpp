#pragma once

#include "geai/gpu_renderer.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace geai::skel {

using Vec3 = gpu::Vec3;
using Mat4 = gpu::Mat4;
using MeshVertex3D = gpu::MeshVertex3D;

inline constexpr u32 kMaxBones = 64u;
inline constexpr f32 kPi = 3.14159265358979323846f;

// ============================================================================
// Vec3 Helpers (Header-Only, Deterministic)
// ============================================================================

inline constexpr Vec3 vec3_add(Vec3 a, Vec3 b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline constexpr Vec3 vec3_sub(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline constexpr Vec3 vec3_scale(Vec3 v, f32 s) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

inline constexpr f32 vec3_dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr Vec3 vec3_cross(Vec3 a, Vec3 b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline f32 vec3_length_sq(Vec3 v) noexcept {
    return vec3_dot(v, v);
}

inline f32 vec3_length(Vec3 v) noexcept {
    return std::sqrt(vec3_length_sq(v));
}

inline Vec3 vec3_normalize(Vec3 v, Vec3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const f32 len_sq = vec3_length_sq(v);
    if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
        return fallback;
    }
    const f32 inv_len = 1.0f / std::sqrt(len_sq);
    return {v.x * inv_len, v.y * inv_len, v.z * inv_len};
}

inline Vec3 vec3_lerp(Vec3 a, Vec3 b, f32 t) noexcept {
    const f32 u = 1.0f - t;
    return {
        a.x * u + b.x * t,
        a.y * u + b.y * t,
        a.z * u + b.z * t,
    };
}

inline bool vec3_is_finite(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// ============================================================================
// Mat4 Helpers (Row-Vector DirectX Layout Matching geai::gpu::Mat4)
// ============================================================================

inline constexpr Mat4 mat4_identity() noexcept {
    Mat4 out{};
    out.m[0] = 1.0f;
    out.m[5] = 1.0f;
    out.m[10] = 1.0f;
    out.m[15] = 1.0f;
    return out;
}

inline constexpr Mat4 mat4_translation(f32 x, f32 y, f32 z) noexcept {
    Mat4 out = mat4_identity();
    out.m[12] = x;
    out.m[13] = y;
    out.m[14] = z;
    return out;
}

inline constexpr Mat4 mat4_scale(f32 x, f32 y, f32 z) noexcept {
    Mat4 out{};
    out.m[0] = x;
    out.m[5] = y;
    out.m[10] = z;
    out.m[15] = 1.0f;
    return out;
}

inline Mat4 mat4_multiply(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out{};
    for (u32 r = 0u; r < 4u; ++r) {
        for (u32 c = 0u; c < 4u; ++c) {
            f32 sum = 0.0f;
            for (u32 k = 0u; k < 4u; ++k) {
                sum += a.m[r * 4u + k] * b.m[k * 4u + c];
            }
            out.m[r * 4u + c] = sum;
        }
    }
    return out;
}

inline Vec3 mat4_transform_point(const Mat4& m, Vec3 p) noexcept {
    return {
        p.x * m.m[0] + p.y * m.m[4] + p.z * m.m[8] + m.m[12],
        p.x * m.m[1] + p.y * m.m[5] + p.z * m.m[9] + m.m[13],
        p.x * m.m[2] + p.y * m.m[6] + p.z * m.m[10] + m.m[14],
    };
}

inline Vec3 mat4_transform_vector(const Mat4& m, Vec3 v) noexcept {
    return {
        v.x * m.m[0] + v.y * m.m[4] + v.z * m.m[8],
        v.x * m.m[1] + v.y * m.m[5] + v.z * m.m[9],
        v.x * m.m[2] + v.y * m.m[6] + v.z * m.m[10],
    };
}

inline Mat4 mat4_inverse(const Mat4& m) noexcept {
    f64 a[16]{};
    for (u32 i = 0u; i < 16u; ++i) {
        a[i] = static_cast<f64>(m.m[i]);
    }

    f64 inv[16]{};
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] +
             a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] -
             a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] +
             a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] -
              a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] -
             a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] +
             a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] -
             a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] +
              a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] +
             a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] -
             a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] +
              a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] -
              a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] -
             a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] +
             a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] -
              a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] +
              a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

    const f64 det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if (!std::isfinite(det) || std::fabs(det) <= 1e-12) {
        return mat4_identity();
    }

    const f64 inv_det = 1.0 / det;
    Mat4 out{};
    for (u32 i = 0u; i < 16u; ++i) {
        out.m[i] = static_cast<f32>(inv[i] * inv_det);
    }
    return out;
}

// ============================================================================
// Quaternion (Unit Rotation Representation)
// ============================================================================

struct Quat {
    f32 x = 0.0f;
    f32 y = 0.0f;
    f32 z = 0.0f;
    f32 w = 1.0f;

    static constexpr Quat identity() noexcept {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }

    static Quat from_axis_angle(Vec3 axis, f32 rad) noexcept {
        if (!std::isfinite(rad) || !vec3_is_finite(axis)) {
            return identity();
        }
        const f32 len_sq = vec3_length_sq(axis);
        if (len_sq <= 1e-12f) {
            return identity();
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        const f32 half = rad * 0.5f;
        const f32 s = std::sin(half);
        const f32 c = std::cos(half);
        return Quat{axis.x * inv_len * s, axis.y * inv_len * s, axis.z * inv_len * s, c}.normalize();
    }

    // Intrinsic Y-X-Z Euler angles (yaw around Y, pitch around X, roll around Z).
    static Quat from_euler(f32 pitch, f32 yaw, f32 roll) noexcept {
        if (!std::isfinite(pitch) || !std::isfinite(yaw) || !std::isfinite(roll)) {
            return identity();
        }
        const f32 hp = pitch * 0.5f;
        const f32 hy = yaw * 0.5f;
        const f32 hr = roll * 0.5f;

        const f32 sp = std::sin(hp);
        const f32 cp = std::cos(hp);
        const f32 sy = std::sin(hy);
        const f32 cy = std::cos(hy);
        const f32 sr = std::sin(hr);
        const f32 cr = std::cos(hr);

        return Quat{
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * cp * cr + sy * sp * sr,
        }
            .normalize();
    }

    f32 dot(const Quat& other) const noexcept {
        return x * other.x + y * other.y + z * other.z + w * other.w;
    }

    Quat conjugate() const noexcept {
        return {-x, -y, -z, w};
    }

    Quat normalize() const noexcept {
        const f32 len_sq = x * x + y * y + z * z + w * w;
        if (!std::isfinite(len_sq) || len_sq <= 1e-12f) {
            return identity();
        }
        const f32 inv_len = 1.0f / std::sqrt(len_sq);
        return {x * inv_len, y * inv_len, z * inv_len, w * inv_len};
    }

    static Quat multiply(const Quat& a, const Quat& b) noexcept {
        return {
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        };
    }

    Quat operator*(const Quat& rhs) const noexcept {
        return multiply(*this, rhs);
    }

    Vec3 rotate_vec3(Vec3 v) const noexcept {
        const Quat q = normalize();
        const Vec3 qv{q.x, q.y, q.z};
        const Vec3 t = vec3_scale(vec3_cross(qv, v), 2.0f);
        return vec3_add(vec3_add(v, vec3_scale(t, q.w)), vec3_cross(qv, t));
    }

    static Quat nlerp(const Quat& a, const Quat& b, f32 t) noexcept {
        if (!std::isfinite(t) || t <= 0.0f) {
            return a.normalize();
        }
        if (t >= 1.0f) {
            return b.normalize();
        }
        const Quat qa = a.normalize();
        Quat qb = b.normalize();
        if (qa.dot(qb) < 0.0f) {
            qb = {-qb.x, -qb.y, -qb.z, -qb.w};
        }
        const f32 u = 1.0f - t;
        return Quat{
            qa.x * u + qb.x * t,
            qa.y * u + qb.y * t,
            qa.z * u + qb.z * t,
            qa.w * u + qb.w * t,
        }
            .normalize();
    }

    static Quat slerp(const Quat& a, const Quat& b, f32 t) noexcept {
        if (!std::isfinite(t) || t <= 0.0f) {
            return a.normalize();
        }
        if (t >= 1.0f) {
            return b.normalize();
        }
        const Quat qa = a.normalize();
        Quat qb = b.normalize();
        f32 d = qa.dot(qb);
        if (d < 0.0f) {
            d = -d;
            qb = {-qb.x, -qb.y, -qb.z, -qb.w};
        }
        if (d > 0.9995f) {
            const f32 u = 1.0f - t;
            return Quat{
                qa.x * u + qb.x * t,
                qa.y * u + qb.y * t,
                qa.z * u + qb.z * t,
                qa.w * u + qb.w * t,
            }
                .normalize();
        }
        if (d > 1.0f) {
            d = 1.0f;
        }
        const f32 theta = std::acos(d);
        const f32 sin_theta = std::sin(theta);
        if (sin_theta <= 1e-6f) {
            return nlerp(qa, qb, t);
        }
        const f32 w0 = std::sin((1.0f - t) * theta) / sin_theta;
        const f32 w1 = std::sin(t * theta) / sin_theta;
        return Quat{
            qa.x * w0 + qb.x * w1,
            qa.y * w0 + qb.y * w1,
            qa.z * w0 + qb.z * w1,
            qa.w * w0 + qb.w * w1,
        }
            .normalize();
    }

    // Row-vector DirectX Mat4 so that mat4_transform_point(q.to_mat4(), v) == q.rotate_vec3(v).
    Mat4 to_mat4() const noexcept {
        const Quat q = normalize();
        const f32 xx = q.x * q.x;
        const f32 yy = q.y * q.y;
        const f32 zz = q.z * q.z;
        const f32 xy = q.x * q.y;
        const f32 xz = q.x * q.z;
        const f32 yz = q.y * q.z;
        const f32 xw = q.x * q.w;
        const f32 yw = q.y * q.w;
        const f32 zw = q.z * q.w;

        Mat4 out{};
        out.m[0] = 1.0f - 2.0f * (yy + zz);
        out.m[1] = 2.0f * (xy + zw);
        out.m[2] = 2.0f * (xz - yw);
        out.m[3] = 0.0f;

        out.m[4] = 2.0f * (xy - zw);
        out.m[5] = 1.0f - 2.0f * (xx + zz);
        out.m[6] = 2.0f * (yz + xw);
        out.m[7] = 0.0f;

        out.m[8] = 2.0f * (xz + yw);
        out.m[9] = 2.0f * (yz - xw);
        out.m[10] = 1.0f - 2.0f * (xx + yy);
        out.m[11] = 0.0f;

        out.m[12] = 0.0f;
        out.m[13] = 0.0f;
        out.m[14] = 0.0f;
        out.m[15] = 1.0f;
        return out;
    }
};

// Row-vector TRS: v' = ((v * S) * R) * T = v * (S * R * T).
inline Mat4 mat4_trs(Vec3 pos, const Quat& rot, Vec3 scale) noexcept {
    Mat4 r = rot.to_mat4();
    r.m[0] *= scale.x;
    r.m[1] *= scale.x;
    r.m[2] *= scale.x;

    r.m[4] *= scale.y;
    r.m[5] *= scale.y;
    r.m[6] *= scale.y;

    r.m[8] *= scale.z;
    r.m[9] *= scale.z;
    r.m[10] *= scale.z;

    r.m[12] = pos.x;
    r.m[13] = pos.y;
    r.m[14] = pos.z;
    r.m[15] = 1.0f;
    return r;
}

// ============================================================================
// Bone Hierarchy & Pose
// ============================================================================

struct BoneTransform {
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Quat rot = Quat::identity();
    Vec3 scale{1.0f, 1.0f, 1.0f};
};

struct Pose {
    std::vector<BoneTransform> bones;

    void resize(usize count) {
        bones.resize(count);
    }

    usize bone_count() const noexcept {
        return bones.size();
    }
};

struct Bone {
    std::string name;
    i32 parent = -1;
    Vec3 bind_pos{0.0f, 0.0f, 0.0f};
    Quat bind_rot = Quat::identity();
    Vec3 bind_scale{1.0f, 1.0f, 1.0f};
    Mat4 inv_bind = mat4_identity();
};

class Skeleton {
public:
    std::vector<Bone> bones;

    i32 add_bone(std::string name,
                 i32 parent,
                 Vec3 bind_pos = {0.0f, 0.0f, 0.0f},
                 Quat bind_rot = Quat::identity(),
                 Vec3 bind_scale = {1.0f, 1.0f, 1.0f}) {
        if (bones.size() >= kMaxBones) {
            return -1;
        }
        if (parent < -1 || (parent >= 0 && static_cast<usize>(parent) >= bones.size())) {
            return -1;
        }
        Bone b{};
        b.name = std::move(name);
        b.parent = parent;
        b.bind_pos = vec3_is_finite(bind_pos) ? bind_pos : Vec3{0.0f, 0.0f, 0.0f};
        b.bind_rot = bind_rot.normalize();
        b.bind_scale = vec3_is_finite(bind_scale) ? bind_scale : Vec3{1.0f, 1.0f, 1.0f};
        b.inv_bind = mat4_identity();
        const i32 idx = static_cast<i32>(bones.size());
        bones.push_back(std::move(b));
        return idx;
    }

    i32 find_bone(std::string_view name) const noexcept {
        for (usize i = 0u; i < bones.size(); ++i) {
            if (bones[i].name == name) {
                return static_cast<i32>(i);
            }
        }
        return -1;
    }

    u32 bone_count() const noexcept {
        return static_cast<u32>(bones.size());
    }

    Pose bind_pose() const {
        Pose pose{};
        pose.bones.resize(bones.size());
        for (usize i = 0u; i < bones.size(); ++i) {
            pose.bones[i].pos = bones[i].bind_pos;
            pose.bones[i].rot = bones[i].bind_rot;
            pose.bones[i].scale = bones[i].bind_scale;
        }
        return pose;
    }

    void compute_inverse_bind_poses() noexcept {
        const usize count = std::min<usize>(bones.size(), kMaxBones);
        Mat4 bind_world[kMaxBones]{};
        for (usize i = 0u; i < count; ++i) {
            const Bone& b = bones[i];
            const Mat4 local = mat4_trs(b.bind_pos, b.bind_rot, b.bind_scale);
            if (b.parent >= 0 && static_cast<usize>(b.parent) < i) {
                bind_world[i] = mat4_multiply(local, bind_world[static_cast<usize>(b.parent)]);
            } else {
                bind_world[i] = local;
            }
            bones[i].inv_bind = mat4_inverse(bind_world[i]);
        }
    }

    void evaluate_world_matrices(const Pose& local,
                                 Mat4* out_world,
                                 Mat4* out_skin) const noexcept {
        const usize count = std::min<usize>(bones.size(), kMaxBones);
        Mat4 scratch_world[kMaxBones]{};
        Mat4* world = (out_world != nullptr) ? out_world : scratch_world;

        for (usize i = 0u; i < count; ++i) {
            const Bone& b = bones[i];
            const Vec3 pos = (i < local.bones.size()) ? local.bones[i].pos : b.bind_pos;
            const Quat rot = (i < local.bones.size()) ? local.bones[i].rot : b.bind_rot;
            const Vec3 scl = (i < local.bones.size()) ? local.bones[i].scale : b.bind_scale;

            const Mat4 local_mat = mat4_trs(pos, rot, scl);
            if (b.parent >= 0 && static_cast<usize>(b.parent) < i) {
                world[i] = mat4_multiply(local_mat, world[static_cast<usize>(b.parent)]);
            } else {
                world[i] = local_mat;
            }

            if (out_skin != nullptr) {
                out_skin[i] = mat4_multiply(b.inv_bind, world[i]);
            }
        }
    }
};

// ============================================================================
// Keyframe Clips & Pose Blending
// ============================================================================

struct PosKey {
    f32 time = 0.0f;
    Vec3 value{0.0f, 0.0f, 0.0f};
};

struct RotKey {
    f32 time = 0.0f;
    Quat value = Quat::identity();
};

struct ScaleKey {
    f32 time = 0.0f;
    Vec3 value{1.0f, 1.0f, 1.0f};
};

struct BoneTrack {
    i32 bone_index = -1;
    std::vector<PosKey> pos_keys;
    std::vector<RotKey> rot_keys;
    std::vector<ScaleKey> scale_keys;
};

struct AnimClip {
    std::string name;
    f32 duration = 0.0f;
    std::vector<BoneTrack> tracks;
};

namespace detail {

inline Vec3 sample_vec3_keys(const std::vector<PosKey>& keys, f32 t, Vec3 fallback) noexcept {
    if (keys.empty()) {
        return fallback;
    }
    if (keys.size() == 1u || t <= keys.front().time) {
        return keys.front().value;
    }
    if (t >= keys.back().time) {
        return keys.back().value;
    }
    usize lo = 0u;
    usize hi = keys.size() - 1u;
    while (lo + 1u < hi) {
        const usize mid = lo + (hi - lo) / 2u;
        if (keys[mid].time <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const f32 span = keys[hi].time - keys[lo].time;
    const f32 alpha = (span > 1e-6f) ? ((t - keys[lo].time) / span) : 0.0f;
    return vec3_lerp(keys[lo].value, keys[hi].value, alpha);
}

inline Vec3 sample_scale_keys(const std::vector<ScaleKey>& keys, f32 t, Vec3 fallback) noexcept {
    if (keys.empty()) {
        return fallback;
    }
    if (keys.size() == 1u || t <= keys.front().time) {
        return keys.front().value;
    }
    if (t >= keys.back().time) {
        return keys.back().value;
    }
    usize lo = 0u;
    usize hi = keys.size() - 1u;
    while (lo + 1u < hi) {
        const usize mid = lo + (hi - lo) / 2u;
        if (keys[mid].time <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const f32 span = keys[hi].time - keys[lo].time;
    const f32 alpha = (span > 1e-6f) ? ((t - keys[lo].time) / span) : 0.0f;
    return vec3_lerp(keys[lo].value, keys[hi].value, alpha);
}

inline Quat sample_rot_keys(const std::vector<RotKey>& keys, f32 t, Quat fallback) noexcept {
    if (keys.empty()) {
        return fallback;
    }
    if (keys.size() == 1u || t <= keys.front().time) {
        return keys.front().value.normalize();
    }
    if (t >= keys.back().time) {
        return keys.back().value.normalize();
    }
    usize lo = 0u;
    usize hi = keys.size() - 1u;
    while (lo + 1u < hi) {
        const usize mid = lo + (hi - lo) / 2u;
        if (keys[mid].time <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const f32 span = keys[hi].time - keys[lo].time;
    const f32 alpha = (span > 1e-6f) ? ((t - keys[lo].time) / span) : 0.0f;
    return Quat::slerp(keys[lo].value, keys[hi].value, alpha);
}

}  // namespace detail

inline void sample_clip(const Skeleton& skeleton,
                        const AnimClip& clip,
                        f32 time_sec,
                        bool loop,
                        Pose& out_pose) {
    const usize bone_count = skeleton.bones.size();
    out_pose.bones.resize(bone_count);
    for (usize i = 0u; i < bone_count; ++i) {
        out_pose.bones[i].pos = skeleton.bones[i].bind_pos;
        out_pose.bones[i].rot = skeleton.bones[i].bind_rot;
        out_pose.bones[i].scale = skeleton.bones[i].bind_scale;
    }

    f32 t = std::isfinite(time_sec) ? time_sec : 0.0f;
    if (clip.duration > 0.0f && std::isfinite(clip.duration)) {
        if (loop) {
            t = std::fmod(t, clip.duration);
            if (t < 0.0f) {
                t += clip.duration;
            }
        } else {
            if (t < 0.0f) {
                t = 0.0f;
            } else if (t > clip.duration) {
                t = clip.duration;
            }
        }
    } else {
        t = 0.0f;
    }

    for (const BoneTrack& track : clip.tracks) {
        if (track.bone_index < 0 || static_cast<usize>(track.bone_index) >= bone_count) {
            continue;
        }
        BoneTransform& dst = out_pose.bones[static_cast<usize>(track.bone_index)];
        if (!track.pos_keys.empty()) {
            dst.pos = detail::sample_vec3_keys(track.pos_keys, t, dst.pos);
        }
        if (!track.rot_keys.empty()) {
            dst.rot = detail::sample_rot_keys(track.rot_keys, t, dst.rot);
        }
        if (!track.scale_keys.empty()) {
            dst.scale = detail::sample_scale_keys(track.scale_keys, t, dst.scale);
        }
    }
}

inline void blend_poses(const Pose& a, const Pose& b, f32 alpha, Pose& out) {
    f32 t = std::isfinite(alpha) ? alpha : 0.0f;
    if (t < 0.0f) {
        t = 0.0f;
    } else if (t > 1.0f) {
        t = 1.0f;
    }

    const usize count = std::min(a.bones.size(), b.bones.size());
    out.bones.resize(count);
    for (usize i = 0u; i < count; ++i) {
        out.bones[i].pos = vec3_lerp(a.bones[i].pos, b.bones[i].pos, t);
        out.bones[i].rot = Quat::slerp(a.bones[i].rot, b.bones[i].rot, t);
        out.bones[i].scale = vec3_lerp(a.bones[i].scale, b.bones[i].scale, t);
    }
}

// ============================================================================
// CPU Linear-Blend Skinning (Up to 4 Bone Influences -> gpu::MeshVertex3D)
// ============================================================================

struct SkinnedVertex {
    Vec3 pos{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    f32 r = 1.0f;
    f32 g = 1.0f;
    f32 b = 1.0f;
    f32 a = 1.0f;
    f32 u = 0.0f;
    f32 v = 0.0f;
    u8 bones[4]{0u, 0u, 0u, 0u};
    f32 weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

inline void skin_mesh(const std::vector<SkinnedVertex>& src,
                      const Mat4* skin_matrices,
                      u32 bone_count,
                      std::vector<gpu::MeshVertex3D>& out_vertices) {
    out_vertices.resize(src.size());
    const u32 clamped_bones = std::min(bone_count, kMaxBones);

    for (usize vi = 0u; vi < src.size(); ++vi) {
        const SkinnedVertex& sv = src[vi];

        f32 total_weight = 0.0f;
        if (skin_matrices != nullptr && clamped_bones > 0u) {
            for (u32 k = 0u; k < 4u; ++k) {
                const f32 w = sv.weights[k];
                if (sv.bones[k] < clamped_bones && std::isfinite(w) && w > 0.0f) {
                    total_weight += w;
                }
            }
        }

        Vec3 out_pos = sv.pos;
        Vec3 out_nrm = vec3_normalize(sv.normal, {0.0f, 1.0f, 0.0f});

        if (total_weight > 1e-8f) {
            const f32 inv_w = 1.0f / total_weight;
            Vec3 p_acc{0.0f, 0.0f, 0.0f};
            Vec3 n_acc{0.0f, 0.0f, 0.0f};

            for (u32 k = 0u; k < 4u; ++k) {
                const f32 w = sv.weights[k];
                const u8 bi = sv.bones[k];
                if (bi < clamped_bones && std::isfinite(w) && w > 0.0f) {
                    const f32 nw = w * inv_w;
                    const Mat4& m = skin_matrices[bi];
                    const Vec3 tp = mat4_transform_point(m, sv.pos);
                    const Vec3 tn = mat4_transform_vector(m, sv.normal);
                    p_acc.x += tp.x * nw;
                    p_acc.y += tp.y * nw;
                    p_acc.z += tp.z * nw;
                    n_acc.x += tn.x * nw;
                    n_acc.y += tn.y * nw;
                    n_acc.z += tn.z * nw;
                }
            }

            if (vec3_is_finite(p_acc)) {
                out_pos = p_acc;
            }
            out_nrm = vec3_normalize(n_acc, {0.0f, 1.0f, 0.0f});
        }

        gpu::MeshVertex3D& dst = out_vertices[vi];
        dst.px = out_pos.x;
        dst.py = out_pos.y;
        dst.pz = out_pos.z;
        dst.nx = out_nrm.x;
        dst.ny = out_nrm.y;
        dst.nz = out_nrm.z;
        dst.r = sv.r;
        dst.g = sv.g;
        dst.b = sv.b;
        dst.a = sv.a;
        dst.u = sv.u;
        dst.v = sv.v;
    }
}

}  // namespace geai::skel
