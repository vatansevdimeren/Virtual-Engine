#include "heap_check.hpp"
#include "test_support.hpp"

#include "geai/skeleton.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

bool approx(geai::f32 a, geai::f32 b, geai::f32 eps = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

bool approx_vec3(geai::skel::Vec3 a, geai::skel::Vec3 b, geai::f32 eps = 1e-4f) {
    return approx(a.x, b.x, eps) && approx(a.y, b.y, eps) && approx(a.z, b.z, eps);
}

bool approx_mat4(const geai::skel::Mat4& a, const geai::skel::Mat4& b, geai::f32 eps = 1e-4f) {
    for (geai::u32 i = 0u; i < 16u; ++i) {
        if (!approx(a.m[i], b.m[i], eps)) {
            return false;
        }
    }
    return true;
}

void test_quaternion_basics() {
    using namespace geai::skel;

    // Identity
    const Quat id = Quat::identity();
    CHECK(approx(id.x, 0.0f) && approx(id.y, 0.0f) && approx(id.z, 0.0f) && approx(id.w, 1.0f));
    CHECK(approx_vec3(id.rotate_vec3({1.5f, -2.0f, 3.25f}), {1.5f, -2.0f, 3.25f}));
    CHECK(approx_mat4(id.to_mat4(), mat4_identity()));

    // 90-degree rotations around X, Y, Z
    const geai::f32 half_pi = kPi * 0.5f;
    const Quat qx = Quat::from_axis_angle({1.0f, 0.0f, 0.0f}, half_pi);
    const Quat qy = Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, half_pi);
    const Quat qz = Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, half_pi);

    CHECK(approx_vec3(qx.rotate_vec3({0.0f, 1.0f, 0.0f}), {0.0f, 0.0f, 1.0f}));
    CHECK(approx_vec3(qy.rotate_vec3({0.0f, 0.0f, 1.0f}), {1.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(qz.rotate_vec3({1.0f, 0.0f, 0.0f}), {0.0f, 1.0f, 0.0f}));

    // to_mat4() matches rotate_vec3() across all axes and Euler combinations
    const Vec3 probe{1.2f, -0.7f, 2.4f};
    CHECK(approx_vec3(mat4_transform_point(qx.to_mat4(), probe), qx.rotate_vec3(probe)));
    CHECK(approx_vec3(mat4_transform_point(qy.to_mat4(), probe), qy.rotate_vec3(probe)));
    CHECK(approx_vec3(mat4_transform_point(qz.to_mat4(), probe), qz.rotate_vec3(probe)));

    const Quat qe = Quat::from_euler(0.4f, -0.8f, 1.1f);
    CHECK(approx_vec3(mat4_transform_point(qe.to_mat4(), probe), qe.rotate_vec3(probe)));

    // Quaternion multiplication order: multiply(a, b).rotate_vec3(v) == a.rotate_vec3(b.rotate_vec3(v))
    const Quat qcomp = Quat::multiply(qy, qz);
    CHECK(approx_vec3(qcomp.rotate_vec3(probe), qy.rotate_vec3(qz.rotate_vec3(probe))));

    // SLERP midpoint between 0 and 90 deg around Z is 45 deg
    const Quat qmid = Quat::slerp(id, qz, 0.5f);
    const geai::f32 inv_sqrt2 = std::sqrt(0.5f);
    CHECK(approx_vec3(qmid.rotate_vec3({1.0f, 0.0f, 0.0f}), {inv_sqrt2, inv_sqrt2, 0.0f}));

    // Shortest-path SLERP when target quaternion is negated (-qz represents same rotation)
    const Quat neg_qz{-qz.x, -qz.y, -qz.z, -qz.w};
    const Quat qmid_short = Quat::slerp(id, neg_qz, 0.5f);
    CHECK(approx_vec3(qmid_short.rotate_vec3({1.0f, 0.0f, 0.0f}), {inv_sqrt2, inv_sqrt2, 0.0f}));

    // NLERP midpoint & shortest-path
    const Quat qnlerp = Quat::nlerp(id, neg_qz, 0.5f);
    CHECK(approx_vec3(qnlerp.rotate_vec3({1.0f, 0.0f, 0.0f}), {inv_sqrt2, inv_sqrt2, 0.0f}));

    // Edge cases: zero axis / NaN / zero quat normalize safely to identity
    const geai::f32 nan_v = std::numeric_limits<geai::f32>::quiet_NaN();
    CHECK(approx_mat4(Quat::from_axis_angle({0.0f, 0.0f, 0.0f}, 1.0f).to_mat4(), mat4_identity()));
    CHECK(approx_mat4(Quat::from_axis_angle({0.0f, 1.0f, 0.0f}, nan_v).to_mat4(), mat4_identity()));
    CHECK(approx_mat4(Quat::from_euler(nan_v, 0.0f, 0.0f).to_mat4(), mat4_identity()));
    const Quat zero_q{0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(approx(zero_q.normalize().w, 1.0f));
}

void test_arm_hierarchy_propagation() {
    using namespace geai::skel;

    // 3-bone arm: shoulder at (0,0,0) -> elbow at (+2,0,0) -> hand at (+2,0,0)
    Skeleton skel;
    const geai::i32 shoulder = skel.add_bone("shoulder", -1, {0.0f, 0.0f, 0.0f});
    const geai::i32 elbow = skel.add_bone("elbow", shoulder, {2.0f, 0.0f, 0.0f});
    const geai::i32 hand = skel.add_bone("hand", elbow, {2.0f, 0.0f, 0.0f});

    CHECK(shoulder == 0);
    CHECK(elbow == 1);
    CHECK(hand == 2);
    CHECK(skel.bone_count() == 3u);
    CHECK(skel.find_bone("elbow") == 1);
    CHECK(skel.find_bone("missing") == -1);
    // Invalid parent rejected
    CHECK(skel.add_bone("bad", 99) == -1);

    skel.compute_inverse_bind_poses();

    // Bind pose: world origins are (0,0,0), (2,0,0), (4,0,0); skin matrices are identity
    Pose pose = skel.bind_pose();
    Mat4 world[3]{};
    Mat4 skin[3]{};
    skel.evaluate_world_matrices(pose, world, skin);

    CHECK(approx_vec3(mat4_transform_point(world[0], {0.0f, 0.0f, 0.0f}), {0.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(mat4_transform_point(world[1], {0.0f, 0.0f, 0.0f}), {2.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(mat4_transform_point(world[2], {0.0f, 0.0f, 0.0f}), {4.0f, 0.0f, 0.0f}));
    CHECK(approx_mat4(skin[0], mat4_identity()));
    CHECK(approx_mat4(skin[1], mat4_identity()));
    CHECK(approx_mat4(skin[2], mat4_identity()));

    // Rotate shoulder +90 deg around Z -> arm points up +Y: elbow at (0,2,0), hand at (0,4,0)
    const geai::f32 half_pi = kPi * 0.5f;
    pose.bones[0].rot = Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, half_pi);
    skel.evaluate_world_matrices(pose, world, skin);

    CHECK(approx_vec3(mat4_transform_point(world[1], {0.0f, 0.0f, 0.0f}), {0.0f, 2.0f, 0.0f}));
    CHECK(approx_vec3(mat4_transform_point(world[2], {0.0f, 0.0f, 0.0f}), {0.0f, 4.0f, 0.0f}));

    // Also bend elbow +90 deg around Z -> forearm points -X: hand at (-2,2,0)
    pose.bones[1].rot = Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, half_pi);
    skel.evaluate_world_matrices(pose, world, skin);

    CHECK(approx_vec3(mat4_transform_point(world[0], {0.0f, 0.0f, 0.0f}), {0.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(mat4_transform_point(world[1], {0.0f, 0.0f, 0.0f}), {0.0f, 2.0f, 0.0f}));
    CHECK(approx_vec3(mat4_transform_point(world[2], {0.0f, 0.0f, 0.0f}), {-2.0f, 2.0f, 0.0f}));

    // Verify null out_world still computes out_skin accurately
    Mat4 skin_only[3]{};
    skel.evaluate_world_matrices(pose, nullptr, skin_only);
    CHECK(approx_mat4(skin_only[0], skin[0]));
    CHECK(approx_mat4(skin_only[1], skin[1]));
    CHECK(approx_mat4(skin_only[2], skin[2]));
}

void test_clip_sampling_and_blending() {
    using namespace geai::skel;

    Skeleton skel;
    const geai::i32 root = skel.add_bone("root", -1, {0.0f, 0.0f, 0.0f});
    const geai::i32 tip = skel.add_bone("tip", root, {1.0f, 0.0f, 0.0f});

    const geai::f32 half_pi = kPi * 0.5f;

    AnimClip clip_a;
    clip_a.name = "raise";
    clip_a.duration = 2.0f;
    BoneTrack track_a;
    track_a.bone_index = root;
    track_a.pos_keys = {{0.0f, {0.0f, 0.0f, 0.0f}}, {2.0f, {0.0f, 4.0f, 0.0f}}};
    track_a.rot_keys = {
        {0.0f, Quat::identity()},
        {2.0f, Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, half_pi)},
    };
    track_a.scale_keys = {{0.0f, {1.0f, 1.0f, 1.0f}}, {2.0f, {3.0f, 3.0f, 3.0f}}};
    clip_a.tracks.push_back(track_a);

    Pose sampled;
    // Midpoint t = 1.0s
    sample_clip(skel, clip_a, 1.0f, false, sampled);
    CHECK(sampled.bone_count() == 2u);
    CHECK(approx_vec3(sampled.bones[0].pos, {0.0f, 2.0f, 0.0f}));
    CHECK(approx_vec3(sampled.bones[0].scale, {2.0f, 2.0f, 2.0f}));
    const geai::f32 inv_sqrt2 = std::sqrt(0.5f);
    CHECK(approx_vec3(sampled.bones[0].rot.rotate_vec3({1.0f, 0.0f, 0.0f}), {inv_sqrt2, inv_sqrt2, 0.0f}));
    // Untracked bone stays at bind pose
    CHECK(approx_vec3(sampled.bones[static_cast<geai::usize>(tip)].pos, {1.0f, 0.0f, 0.0f}));

    // Non-looping clamp past duration
    sample_clip(skel, clip_a, 5.0f, false, sampled);
    CHECK(approx_vec3(sampled.bones[0].pos, {0.0f, 4.0f, 0.0f}));

    // Looping wrap (t = 3.0s wraps to 1.0s; negative t = -1.0s wraps to 1.0s)
    sample_clip(skel, clip_a, 3.0f, true, sampled);
    CHECK(approx_vec3(sampled.bones[0].pos, {0.0f, 2.0f, 0.0f}));
    sample_clip(skel, clip_a, -1.0f, true, sampled);
    CHECK(approx_vec3(sampled.bones[0].pos, {0.0f, 2.0f, 0.0f}));

    // Crossfade blending between Pose A (0 deg, pos 0) and Pose B (90 deg, pos 10, negated quat)
    Pose pose_a = skel.bind_pose();
    Pose pose_b = skel.bind_pose();
    pose_b.bones[0].pos = {10.0f, 0.0f, 0.0f};
    const Quat q90 = Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, half_pi);
    pose_b.bones[0].rot = {-q90.x, -q90.y, -q90.z, -q90.w};  // opposite hemisphere
    pose_b.bones[0].scale = {2.0f, 2.0f, 2.0f};

    Pose blended;
    blend_poses(pose_a, pose_b, 0.5f, blended);
    CHECK(approx_vec3(blended.bones[0].pos, {5.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3(blended.bones[0].scale, {1.5f, 1.5f, 1.5f}));
    CHECK(approx_vec3(blended.bones[0].rot.rotate_vec3({1.0f, 0.0f, 0.0f}), {inv_sqrt2, inv_sqrt2, 0.0f}));
}

void test_lbs_skinning() {
    using namespace geai::skel;

    // 2-bone arm: bone 0 at (0,0,0), bone 1 at (2,0,0)
    Skeleton skel;
    skel.add_bone("upper", -1, {0.0f, 0.0f, 0.0f});
    skel.add_bone("lower", 0, {2.0f, 0.0f, 0.0f});
    skel.compute_inverse_bind_poses();

    std::vector<SkinnedVertex> mesh;
    // Vertex 0: 100% bone 0 at (1, 0, 0), normal (0, 1, 0)
    SkinnedVertex v0{};
    v0.pos = {1.0f, 0.0f, 0.0f};
    v0.normal = {0.0f, 1.0f, 0.0f};
    v0.r = 0.2f;
    v0.g = 0.6f;
    v0.b = 0.9f;
    v0.a = 1.0f;
    v0.u = 0.25f;
    v0.v = 0.75f;
    v0.bones[0] = 0u;
    v0.weights[0] = 1.0f;
    mesh.push_back(v0);

    // Vertex 1: 100% bone 1 at (4, 0, 0), normal (0, 1, 0)
    SkinnedVertex v1{};
    v1.pos = {4.0f, 0.0f, 0.0f};
    v1.normal = {0.0f, 1.0f, 0.0f};
    v1.bones[0] = 1u;
    v1.weights[0] = 1.0f;
    mesh.push_back(v1);

    // Vertex 2: 50/50 blend between bone 0 and bone 1 at (2, 0, 0) (unnormalized weights 2.0 + 2.0)
    SkinnedVertex v2{};
    v2.pos = {2.0f, 0.0f, 0.0f};
    v2.normal = {0.0f, 1.0f, 0.0f};
    v2.bones[0] = 0u;
    v2.bones[1] = 1u;
    v2.weights[0] = 2.0f;
    v2.weights[1] = 2.0f;
    mesh.push_back(v2);

    // Vertex 3: Invalid bone index + NaN weight -> must fall back cleanly to finite unskinned vertex
    SkinnedVertex v3{};
    v3.pos = {0.5f, 1.0f, -0.5f};
    v3.normal = {0.0f, 0.0f, 1.0f};
    v3.bones[0] = 99u;
    v3.weights[0] = std::numeric_limits<geai::f32>::quiet_NaN();
    mesh.push_back(v3);

    // Pose: bone 0 stays identity, bone 1 bends +90 deg around Z at elbow (2, 0, 0)
    Pose pose = skel.bind_pose();
    pose.bones[1].rot = Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, kPi * 0.5f);

    Mat4 world[2]{};
    Mat4 skin[2]{};
    skel.evaluate_world_matrices(pose, world, skin);

    std::vector<geai::gpu::MeshVertex3D> out;
    skin_mesh(mesh, skin, skel.bone_count(), out);

    CHECK(out.size() == 4u);

    // Vertex 0: unchanged by bone 0 (identity)
    CHECK(approx_vec3({out[0].px, out[0].py, out[0].pz}, {1.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3({out[0].nx, out[0].ny, out[0].nz}, {0.0f, 1.0f, 0.0f}));
    CHECK(approx(out[0].r, 0.2f) && approx(out[0].u, 0.25f) && approx(out[0].v, 0.75f));

    // Vertex 1: (4,0,0) is +2 along X from elbow (2,0,0) -> rotated +90 deg Z -> (2, 2, 0), normal (-1, 0, 0)
    CHECK(approx_vec3({out[1].px, out[1].py, out[1].pz}, {2.0f, 2.0f, 0.0f}));
    CHECK(approx_vec3({out[1].nx, out[1].ny, out[1].nz}, {-1.0f, 0.0f, 0.0f}));

    // Vertex 2: (2,0,0) is right at the elbow joint -> stays at (2,0,0); normal blends (0,1,0) and (-1,0,0) -> (-0.707, 0.707, 0)
    const geai::f32 inv_sqrt2 = std::sqrt(0.5f);
    CHECK(approx_vec3({out[2].px, out[2].py, out[2].pz}, {2.0f, 0.0f, 0.0f}));
    CHECK(approx_vec3({out[2].nx, out[2].ny, out[2].nz}, {-inv_sqrt2, inv_sqrt2, 0.0f}));

    // Vertex 3: finite fallback
    CHECK(approx_vec3({out[3].px, out[3].py, out[3].pz}, {0.5f, 1.0f, -0.5f}));
    CHECK(approx_vec3({out[3].nx, out[3].ny, out[3].nz}, {0.0f, 0.0f, 1.0f}));

    // Every output field must be finite and every normal unit length
    for (const geai::gpu::MeshVertex3D& v : out) {
        CHECK(std::isfinite(v.px) && std::isfinite(v.py) && std::isfinite(v.pz));
        CHECK(std::isfinite(v.nx) && std::isfinite(v.ny) && std::isfinite(v.nz));
        const geai::f32 nlen = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
        CHECK(approx(nlen, 1.0f));
    }
}

}  // namespace

int main() {
    test_quaternion_basics();
    test_arm_hierarchy_propagation();
    test_clip_sampling_and_blending();
    test_lbs_skinning();
    return ::test::finish("test_skeleton");
}
