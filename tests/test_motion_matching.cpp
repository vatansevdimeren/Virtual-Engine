#include "geai/motion_matching.hpp"
#include "test_support.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace {

bool approx_eq(geai::f32 a, geai::f32 b, geai::f32 eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_blend_space_2d() {
    using namespace geai::motion;

    // Empty input returns empty weights.
    const auto empty_w = evaluate_blend_space_2d({}, 0.5f, 0.5f);
    CHECK(empty_w.empty());

    // Single sample always gets weight 1.0f.
    const std::vector<BlendSample2D> single = {{1.0f, 2.0f, 42u}};
    const auto single_w = evaluate_blend_space_2d(single, -3.0f, 5.0f);
    CHECK(single_w.size() == 1u);
    CHECK(single_w[0].clip_id == 42u);
    CHECK(approx_eq(single_w[0].weight, 1.0f));

    // Four corners of a unit square.
    BlendSpace2D bs;
    bs.add_sample(0.0f, 0.0f, 1u);
    bs.add_sample(1.0f, 0.0f, 2u);
    bs.add_sample(0.0f, 1.0f, 3u);
    bs.add_sample(1.0f, 1.0f, 4u);

    // Exact coincident sample gives exact 1.0f on that clip and 0.0f elsewhere.
    const auto exact = bs.evaluate(1.0f, 0.0f);
    CHECK(exact.size() == 4u);
    CHECK(exact[0].weight == 0.0f);
    CHECK(exact[1].clip_id == 2u && exact[1].weight == 1.0f);
    CHECK(exact[2].weight == 0.0f);
    CHECK(exact[3].weight == 0.0f);

    // Center point yields equal weights summing to 1.0f.
    const auto center = bs.evaluate(0.5f, 0.5f);
    geai::f32 sum = 0.0f;
    for (const auto& w : center) {
        CHECK(approx_eq(w.weight, 0.25f));
        sum += w.weight;
    }
    CHECK(approx_eq(sum, 1.0f));

    // Near corner favors closest sample deterministically.
    const auto near_top_right = bs.evaluate(0.9f, 0.9f);
    CHECK(near_top_right[3].clip_id == 4u);
    CHECK(near_top_right[3].weight > near_top_right[0].weight);
    CHECK(near_top_right[3].weight > near_top_right[1].weight);
    CHECK(near_top_right[3].weight > near_top_right[2].weight);

    geai::f32 near_sum = 0.0f;
    for (const auto& w : near_top_right) {
        near_sum += w.weight;
    }
    CHECK(approx_eq(near_sum, 1.0f));

    // Determinism check.
    const auto repeat = bs.evaluate(0.9f, 0.9f);
    CHECK(repeat.size() == near_top_right.size());
    for (geai::usize i = 0; i < repeat.size(); ++i) {
        CHECK(repeat[i].clip_id == near_top_right[i].clip_id);
        CHECK(repeat[i].weight == near_top_right[i].weight);
    }
}

void test_root_motion_extraction() {
    using namespace geai::motion;

    // Simple linear translation and rotation.
    const auto d1 = extract_root_motion({1.0f, 2.0f, 3.0f}, 0.5f, {4.0f, 2.0f, 7.0f}, 1.25f);
    CHECK(approx_eq(d1.delta_pos.x, 3.0f));
    CHECK(approx_eq(d1.delta_pos.y, 0.0f));
    CHECK(approx_eq(d1.delta_pos.z, 4.0f));
    CHECK(approx_eq(d1.delta_yaw, 0.75f));

    // Shortest-arc wrap across +pi -> -pi.
    const auto d_pos_wrap = extract_root_motion({}, kPi - 0.1f, {}, -kPi + 0.15f);
    CHECK(approx_eq(d_pos_wrap.delta_yaw, 0.25f));

    // Shortest-arc wrap across -pi -> +pi.
    const auto d_neg_wrap = extract_root_motion({}, -kPi + 0.1f, {}, kPi - 0.2f);
    CHECK(approx_eq(d_neg_wrap.delta_yaw, -0.3f));

    // Non-finite yaw safely yields 0.0f.
    const auto d_nan = extract_root_motion({}, 0.0f, {}, std::numeric_limits<geai::f32>::quiet_NaN());
    CHECK(d_nan.delta_yaw == 0.0f);
}

void test_motion_matching() {
    using namespace geai::motion;

    // Empty database.
    MotionFeature q{};
    q.left_foot = {-0.2f, 0.0f, 0.4f};
    q.right_foot = {0.2f, 0.0f, -0.3f};
    q.vel = {0.0f, 0.0f, 3.0f};
    q.future_dir = {0.0f, 0.0f, 1.0f};
    q.speed = 3.0f;

    const auto empty_res = query_motion_matching({}, q);
    CHECK(!empty_res.found);

    MotionDatabase db;
    MotionFeature idle{};
    idle.clip_id = 10u;
    idle.frame = 0u;
    idle.vel = {0.0f, 0.0f, 0.0f};
    idle.future_dir = {0.0f, 0.0f, 1.0f};
    idle.speed = 0.0f;
    db.add_feature(idle);

    MotionFeature run{};
    run.clip_id = 20u;
    run.frame = 14u;
    run.left_foot = {-0.19f, 0.0f, 0.41f};
    run.right_foot = {0.21f, 0.0f, -0.29f};
    run.vel = {0.0f, 0.0f, 3.05f};
    run.future_dir = {0.0f, 0.0f, 1.0f};
    run.speed = 3.05f;
    db.add_feature(run);

    MotionFeature strafe{};
    strafe.clip_id = 30u;
    strafe.frame = 7u;
    strafe.vel = {3.0f, 0.0f, 0.0f};
    strafe.future_dir = {1.0f, 0.0f, 0.0f};
    strafe.speed = 3.0f;
    db.add_feature(strafe);

    const auto res = db.query(q);
    CHECK(res.found);
    CHECK(res.clip_id == 20u);
    CHECK(res.frame == 14u);
    CHECK(res.cost >= 0.0f && res.cost < 0.05f);

    // Deterministic tie-breaking: first matching entry wins.
    MotionFeature tie = run;
    tie.clip_id = 99u;
    tie.frame = 1u;
    db.add_feature(tie);
    const auto tie_res = db.query(q);
    CHECK(tie_res.clip_id == 20u);
    CHECK(tie_res.frame == 14u);

    // Custom weights can flip selection toward future_dir match.
    MotionFeature dir_query = idle;
    dir_query.future_dir = {1.0f, 0.0f, 0.0f};
    const auto dir_res = db.query(dir_query, 0.0f, 0.0f, 10.0f);
    CHECK(dir_res.clip_id == 30u);
}

void test_morph_targets_and_lipsync() {
    using namespace geai::motion;

    MorphTargetMesh mesh;
    mesh.base_verts = {
        {0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
    };
    mesh.targets.push_back(MorphTarget{
        "smile",
        {{1u, {0.2f, 0.4f, 0.0f}}, {99u, {5.0f, 5.0f, 5.0f}}},  // OOB index safely ignored
    });
    mesh.targets.push_back(MorphTarget{
        "jaw_open",
        {{0u, {0.0f, -0.5f, 0.1f}}, {1u, {0.0f, -0.2f, 0.0f}}},
    });

    std::vector<Vec3> out;
    // Out-of-range weights clamped to [0, 1].
    mesh.evaluate({2.5f, -0.4f}, out);
    CHECK(out.size() == 3u);
    CHECK(approx_eq(out[0].y, 0.0f));
    CHECK(approx_eq(out[1].x, 1.2f));
    CHECK(approx_eq(out[1].y, 0.4f));
    CHECK(approx_eq(out[2].y, 1.0f));

    // Blended weights.
    mesh.evaluate({0.5f, 1.0f}, out);
    CHECK(approx_eq(out[0].y, -0.5f));
    CHECK(approx_eq(out[0].z, 0.1f));
    CHECK(approx_eq(out[1].x, 1.1f));
    CHECK(approx_eq(out[1].y, 0.0f));  // +0.2 - 0.2

    // Lip-sync RMS mapping.
    CHECK(audio_rms_to_jaw_weight(0.0f) == 0.0f);
    CHECK(audio_rms_to_jaw_weight(-0.2f) == 0.0f);
    CHECK(audio_rms_to_jaw_weight(std::numeric_limits<geai::f32>::quiet_NaN()) == 0.0f);
    CHECK(audio_rms_to_jaw_weight(0.005f) == 0.0f);
    const geai::f32 w_low = audio_rms_to_jaw_weight(0.10f);
    const geai::f32 w_mid = audio_rms_to_jaw_weight(0.20f);
    const geai::f32 w_high = audio_rms_to_jaw_weight(0.50f);
    CHECK(w_low > 0.0f && w_low < 1.0f);
    CHECK(w_mid > w_low && w_mid < 1.0f);
    CHECK(approx_eq(w_high, 1.0f));
}

void test_active_ragdoll_joint() {
    using namespace geai::motion;

    // PD motor drives joint smoothly toward target pose.
    ActiveRagdollJoint joint{};
    joint.angle = -0.8f;
    joint.ang_vel = 0.0f;
    joint.min_angle = -1.2f;
    joint.max_angle = 1.2f;
    joint.stiffness = 50.0f;
    joint.damping = 10.0f;

    const geai::f32 target = 0.6f;
    for (int i = 0; i < 240; ++i) {
        step_active_ragdoll_joint(joint, target, 1.0f, 1.0f / 60.0f);
        CHECK(joint.angle >= joint.min_angle && joint.angle <= joint.max_angle);
    }
    CHECK(approx_eq(joint.angle, target, 0.02f));
    CHECK(approx_eq(joint.ang_vel, 0.0f, 0.1f));

    // Hard limit clamping & velocity reflection.
    ActiveRagdollJoint limit_joint{};
    limit_joint.angle = 1.15f;
    limit_joint.ang_vel = 10.0f;
    limit_joint.min_angle = -1.2f;
    limit_joint.max_angle = 1.2f;
    step_active_ragdoll_joint(limit_joint, 1.2f, 0.0f, 0.05f);
    CHECK(limit_joint.angle == 1.2f);
    CHECK(limit_joint.ang_vel <= 0.0f);  // Reflected and damped.

    // Zero or negative dt leaves state unchanged.
    const geai::f32 prev_angle = limit_joint.angle;
    const geai::f32 prev_vel = limit_joint.ang_vel;
    step_active_ragdoll_joint(limit_joint, -1.0f, 1.0f, 0.0f);
    CHECK(limit_joint.angle == prev_angle && limit_joint.ang_vel == prev_vel);

    // Non-finite target_angle and joint state are sanitized and never produce NaNs.
    const geai::f32 qnan = std::numeric_limits<geai::f32>::quiet_NaN();
    ActiveRagdollJoint nan_joint{};
    nan_joint.angle = 0.25f;
    nan_joint.ang_vel = 0.5f;
    nan_joint.min_angle = -1.2f;
    nan_joint.max_angle = 1.2f;
    step_active_ragdoll_joint(nan_joint, qnan, 1.0f, 1.0f / 60.0f);
    CHECK(std::isfinite(nan_joint.angle));
    CHECK(std::isfinite(nan_joint.ang_vel));
    CHECK(nan_joint.angle >= nan_joint.min_angle && nan_joint.angle <= nan_joint.max_angle);

    nan_joint.angle = qnan;
    nan_joint.ang_vel = qnan;
    step_active_ragdoll_joint(nan_joint, 0.5f, 1.0f, 1.0f / 60.0f);
    CHECK(std::isfinite(nan_joint.angle));
    CHECK(std::isfinite(nan_joint.ang_vel));
    CHECK(nan_joint.angle >= nan_joint.min_angle && nan_joint.angle <= nan_joint.max_angle);
}

}  // namespace

int main() {
    test_blend_space_2d();
    test_root_motion_extraction();
    test_motion_matching();
    test_morph_targets_and_lipsync();
    test_active_ragdoll_joint();
    return ::test::finish("test_motion_matching");
}
