#include "geai/ik_solver.hpp"

#include "test_support.hpp"

#include <cmath>

namespace {

using geai::f32;
using geai::u32;
using geai::ik::FabrikChain;
using geai::ik::Quat;
using geai::ik::TwoBoneIkResult;
using geai::ik::Vec3;
using geai::ik::solve_look_at_rotation;
using geai::ik::solve_two_bone_ik;

bool near_f32(f32 a, f32 b, f32 eps = 1e-4f) noexcept {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

bool near_vec3(Vec3 a, Vec3 b, f32 eps = 1e-4f) noexcept {
    return near_f32(a.x, b.x, eps) && near_f32(a.y, b.y, eps) && near_f32(a.z, b.z, eps);
}

bool is_unit_quat(Quat q, f32 eps = 1e-4f) noexcept {
    const f32 len_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return near_f32(len_sq, 1.0f, eps);
}

void test_two_bone_ik_reachable_and_pole() {
    const Vec3 root{0.0f, 2.0f, 0.0f};
    const Vec3 mid{0.0f, 1.0f, 0.0f};
    const Vec3 end{0.0f, 0.0f, 0.0f};
    const Vec3 target{0.0f, 0.6f, 0.2f};
    const Vec3 pole_forward{0.0f, 0.0f, 1.0f};

    const f32 len_a = geai::skel::vec3_length(geai::skel::vec3_sub(mid, root));
    const f32 len_b = geai::skel::vec3_length(geai::skel::vec3_sub(end, mid));

    const TwoBoneIkResult res = solve_two_bone_ik(root, mid, end, target, pole_forward);
    CHECK(res.reachable);
    CHECK(near_vec3(res.end_pos, target, 1e-3f));
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(res.mid_pos, root)), len_a, 1e-3f));
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(res.end_pos, res.mid_pos)), len_b, 1e-3f));
    CHECK(is_unit_quat(res.root_rot));
    CHECK(is_unit_quat(res.mid_rot));

    // Pole points toward +Z, so the bent knee must be in front of the root->target line.
    const Vec3 dir = geai::skel::vec3_normalize(geai::skel::vec3_sub(target, root));
    const Vec3 to_mid = geai::skel::vec3_sub(res.mid_pos, root);
    const Vec3 mid_perp = geai::skel::vec3_sub(to_mid, geai::skel::vec3_scale(dir, geai::skel::vec3_dot(to_mid, dir)));
    CHECK(geai::skel::vec3_dot(mid_perp, pole_forward) > 0.0f);

    // Opposite pole flips bend direction cleanly.
    const Vec3 pole_back{0.0f, 0.0f, -1.0f};
    const TwoBoneIkResult res_back = solve_two_bone_ik(root, mid, end, target, pole_back);
    CHECK(res_back.reachable);
    CHECK(near_vec3(res_back.end_pos, target, 1e-3f));
    const Vec3 to_mid_back = geai::skel::vec3_sub(res_back.mid_pos, root);
    const Vec3 mid_perp_back =
        geai::skel::vec3_sub(to_mid_back, geai::skel::vec3_scale(dir, geai::skel::vec3_dot(to_mid_back, dir)));
    CHECK(geai::skel::vec3_dot(mid_perp_back, pole_back) > 0.0f);

    // Rotations align original bone directions with solved bone directions.
    const Vec3 orig_u_dir = geai::skel::vec3_normalize(geai::skel::vec3_sub(mid, root));
    const Vec3 orig_l_dir = geai::skel::vec3_normalize(geai::skel::vec3_sub(end, mid));
    const Vec3 new_u_dir = geai::skel::vec3_normalize(geai::skel::vec3_sub(res.mid_pos, root));
    const Vec3 new_l_dir = geai::skel::vec3_normalize(geai::skel::vec3_sub(res.end_pos, res.mid_pos));
    CHECK(near_vec3(res.root_rot.rotate_vec3(orig_u_dir), new_u_dir, 1e-3f));
    CHECK(near_vec3(Quat::multiply(res.root_rot, res.mid_rot).rotate_vec3(orig_l_dir), new_l_dir, 1e-3f));
}

void test_two_bone_ik_clamping_and_degenerate() {
    const Vec3 root{0.0f, 0.0f, 0.0f};
    const Vec3 mid{0.0f, 1.5f, 0.0f};
    const Vec3 end{0.0f, 2.5f, 0.0f};  // len_a = 1.5, len_b = 1.0, max = 2.5, min = 0.5
    const Vec3 pole{0.0f, 0.0f, 1.0f};

    // Out of reach beyond max extension.
    const Vec3 far_target{5.0f, 0.0f, 0.0f};
    const TwoBoneIkResult far_res = solve_two_bone_ik(root, mid, end, far_target, pole);
    CHECK(!far_res.reachable);
    CHECK(near_vec3(far_res.mid_pos, {1.5f, 0.0f, 0.0f}, 1e-3f));
    CHECK(near_vec3(far_res.end_pos, {2.5f, 0.0f, 0.0f}, 1e-3f));
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(far_res.mid_pos, root)), 1.5f, 1e-3f));
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(far_res.end_pos, far_res.mid_pos)), 1.0f, 1e-3f));

    // Inside minimum reach sphere.
    const Vec3 near_target{0.0f, 0.1f, 0.0f};
    const TwoBoneIkResult near_res = solve_two_bone_ik(root, mid, end, near_target, pole);
    CHECK(!near_res.reachable);
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(near_res.end_pos, root)), 0.5f, 1e-3f));
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(near_res.mid_pos, root)), 1.5f, 1e-3f));
    CHECK(near_f32(geai::skel::vec3_length(geai::skel::vec3_sub(near_res.end_pos, near_res.mid_pos)), 1.0f, 1e-3f));

    // Degenerate zero-length bone returns safely without NaN.
    const TwoBoneIkResult bad_res = solve_two_bone_ik(root, root, end, far_target, pole);
    CHECK(!bad_res.reachable);
    CHECK(geai::skel::vec3_is_finite(bad_res.mid_pos));
    CHECK(geai::skel::vec3_is_finite(bad_res.end_pos));
}

void test_fabrik_5_joint_chain() {
    const Vec3 bind_joints[5] = {
        {0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 2.0f, 0.0f},
        {0.0f, 3.0f, 0.0f},
        {0.0f, 4.0f, 0.0f},
    };

    FabrikChain chain{};
    CHECK(!chain.init(nullptr, 5u));
    CHECK(!chain.init(bind_joints, 1u));
    CHECK(!chain.init(bind_joints, FabrikChain::kMaxJoints + 1u));
    CHECK(chain.init(bind_joints, 5u));
    CHECK(chain.count == 5u);
    CHECK(near_f32(chain.total_length, 4.0f, 1e-5f));

    // Reachable 3D target.
    const Vec3 target{2.0f, 1.5f, 1.0f};
    const bool converged = chain.solve(target, 32u, 1e-3f);
    CHECK(converged);
    CHECK(near_vec3(chain.joints[0], bind_joints[0], 1e-5f));
    CHECK(near_vec3(chain.end_effector(), target, 1e-3f));

    for (u32 i = 0u; i + 1u < chain.count; ++i) {
        const f32 seg_len = geai::skel::vec3_length(geai::skel::vec3_sub(chain.joints[i + 1u], chain.joints[i]));
        CHECK(near_f32(seg_len, 1.0f, 1e-3f));
    }

    // Out-of-reach target: full straight extension preserving exact segment lengths.
    const Vec3 far_target{6.0f, 0.0f, 0.0f};
    const bool far_converged = chain.solve(far_target, 16u, 1e-3f);
    CHECK(!far_converged);
    CHECK(near_vec3(chain.joints[0], bind_joints[0], 1e-5f));
    CHECK(near_vec3(chain.end_effector(), {4.0f, 0.0f, 0.0f}, 1e-3f));
    for (u32 i = 0u; i + 1u < chain.count; ++i) {
        const f32 seg_len = geai::skel::vec3_length(geai::skel::vec3_sub(chain.joints[i + 1u], chain.joints[i]));
        CHECK(near_f32(seg_len, 1.0f, 1e-3f));
    }
}

void test_look_at_rotation() {
    const Vec3 origin{1.0f, 2.0f, 3.0f};
    const Vec3 targets[] = {
        {1.0f, 2.0f, 10.0f},   // +Z (identity)
        {10.0f, 2.0f, 3.0f},   // +X
        {-5.0f, 2.0f, 3.0f},   // -X
        {1.0f, 2.0f, -7.0f},   // -Z
        {4.0f, 5.0f, 8.0f},    // diagonal
        {1.0f, 12.0f, 3.0f},   // straight up (+Y, collinear with default up)
        {1.0f, -8.0f, 3.0f},   // straight down (-Y, collinear with default up)
    };

    for (const Vec3& target : targets) {
        const Quat q = solve_look_at_rotation(origin, target);
        CHECK(is_unit_quat(q));
        const Vec3 forward = q.rotate_vec3({0.0f, 0.0f, 1.0f});
        const Vec3 expected = geai::skel::vec3_normalize(geai::skel::vec3_sub(target, origin));
        CHECK(near_vec3(forward, expected, 1e-3f));
    }

    // Coincident origin and target yields identity safely.
    const Quat id = solve_look_at_rotation(origin, origin);
    CHECK(is_unit_quat(id));
    CHECK(near_vec3(id.rotate_vec3({0.0f, 0.0f, 1.0f}), {0.0f, 0.0f, 1.0f}, 1e-5f));
}

}  // namespace

int main() {
    test_two_bone_ik_reachable_and_pole();
    test_two_bone_ik_clamping_and_degenerate();
    test_fabrik_5_joint_chain();
    test_look_at_rotation();
    return ::test::finish("test_ik_solver");
}
