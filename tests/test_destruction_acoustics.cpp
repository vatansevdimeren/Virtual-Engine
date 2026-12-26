#include "test_support.hpp"

#include "geai/destruction_acoustics.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

bool is_finite_shard(const geai::destruct::FractureShard& s) noexcept {
    return std::isfinite(s.pos.x) && std::isfinite(s.pos.y) && std::isfinite(s.pos.z) &&
           std::isfinite(s.vel.x) && std::isfinite(s.vel.y) && std::isfinite(s.vel.z) &&
           std::isfinite(s.half_extents.x) && std::isfinite(s.half_extents.y) && std::isfinite(s.half_extents.z) &&
           std::isfinite(s.ang_vel.x) && std::isfinite(s.ang_vel.y) && std::isfinite(s.ang_vel.z) &&
           std::isfinite(s.mass) && std::isfinite(s.life);
}

void test_fracture_determinism_and_mass_conservation() {
    using namespace geai::destruct;

    const Vec3 center{2.0f, 3.0f, -1.0f};
    const Vec3 he{1.5f, 2.0f, 1.0f};
    const Vec3 impact{2.0f, 3.0f, -1.0f};
    const geai::f32 expected_mass = (2.0f * he.x) * (2.0f * he.y) * (2.0f * he.z);

    const auto a = fracture_box(center, he, impact, 12.0f, 16u, 0xCAFEBABE12345678ULL);
    const auto b = fracture_box(center, he, impact, 12.0f, 16u, 0xCAFEBABE12345678ULL);
    const auto c = fracture_box(center, he, impact, 12.0f, 16u, 0xDEADBEEF87654321ULL);

    CHECK(a.size() == 16u);
    CHECK(b.size() == 16u);
    CHECK(c.size() == 16u);

    geai::f32 mass_sum = 0.0f;
    bool any_diff_seed = false;
    for (geai::usize i = 0u; i < a.size(); ++i) {
        CHECK(is_finite_shard(a[i]));
        CHECK(a[i].id == static_cast<geai::u32>(i));
        CHECK(a[i].mass > 0.0f);
        CHECK(a[i].half_extents.x > 0.0f);
        CHECK(a[i].half_extents.y > 0.0f);
        CHECK(a[i].half_extents.z > 0.0f);
        CHECK(a[i].life > 0.0f);

        // Bit-exact determinism for identical seeds.
        CHECK(a[i].pos.x == b[i].pos.x && a[i].pos.y == b[i].pos.y && a[i].pos.z == b[i].pos.z);
        CHECK(a[i].vel.x == b[i].vel.x && a[i].vel.y == b[i].vel.y && a[i].vel.z == b[i].vel.z);
        CHECK(a[i].mass == b[i].mass);
        CHECK(a[i].ang_vel.x == b[i].ang_vel.x);

        if (a[i].pos.x != c[i].pos.x || a[i].vel.y != c[i].vel.y) {
            any_diff_seed = true;
        }
        mass_sum += a[i].mass;
    }

    CHECK(any_diff_seed);
    CHECK(std::fabs(mass_sum - expected_mass) < 1e-3f);

    // Single shard and zero shard edge cases.
    const auto empty = fracture_box(center, he, impact, 10.0f, 0u, 1ULL);
    CHECK(empty.empty());

    const auto one = fracture_box(center, he, impact, 10.0f, 1u, 1ULL);
    CHECK(one.size() == 1u);
    CHECK(std::fabs(one[0].mass - expected_mass) < 1e-4f);
    CHECK(is_finite_shard(one[0]));
}

void test_fracture_radial_dispersion_and_nan_safety() {
    using namespace geai::destruct;

    const Vec3 center{0.0f, 2.0f, 0.0f};
    const Vec3 he{2.0f, 2.0f, 2.0f};
    const Vec3 impact{0.0f, 2.0f, 0.0f};

    const auto shards = fracture_box(center, he, impact, 18.0f, 24u, 42ULL);
    CHECK(shards.size() == 24u);

    geai::u32 outward_count = 0u;
    for (const auto& s : shards) {
        CHECK(is_finite_shard(s));
        const geai::f32 dx = s.pos.x - impact.x;
        const geai::f32 dy = s.pos.y - impact.y;
        const geai::f32 dz = s.pos.z - impact.z;
        const geai::f32 dist_sq = dx * dx + dy * dy + dz * dz;
        if (dist_sq > 1e-4f) {
            const geai::f32 radial_dot = s.vel.x * dx + s.vel.y * dy + s.vel.z * dz;
            if (radial_dot > 0.0f) {
                ++outward_count;
            }
        } else {
            ++outward_count;
        }
        const geai::f32 spin_sq = s.ang_vel.x * s.ang_vel.x + s.ang_vel.y * s.ang_vel.y + s.ang_vel.z * s.ang_vel.z;
        CHECK(spin_sq > 0.0f);
    }
    CHECK(outward_count == shards.size());

    // NaN / Inf inputs must never produce NaNs.
    const geai::f32 qnan = std::numeric_limits<geai::f32>::quiet_NaN();
    const geai::f32 inf = std::numeric_limits<geai::f32>::infinity();
    const auto safe_shards = fracture_box({qnan, 1.0f, inf}, {1.0f, qnan, 1.0f}, {0.0f, qnan, 0.0f}, qnan, 8u, 99ULL);
    CHECK(safe_shards.size() == 8u);
    for (const auto& s : safe_shards) {
        CHECK(is_finite_shard(s));
    }

    // 2D slab (zero z half-extent).
    const auto slab = fracture_box({0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 8.0f, 12u, 7ULL);
    CHECK(slab.size() == 12u);
    for (const auto& s : slab) {
        CHECK(is_finite_shard(s));
        CHECK(s.mass > 0.0f);
    }
}

void test_step_debris_bounce_and_expiration() {
    using namespace geai::destruct;

    std::vector<FractureShard> shards;
    FractureShard bouncer{};
    bouncer.id = 1u;
    bouncer.pos = {0.0f, 0.2f, 0.0f};
    bouncer.vel = {5.0f, -10.0f, -4.0f};
    bouncer.half_extents = {0.25f, 0.25f, 0.25f};
    bouncer.ang_vel = {2.0f, 2.0f, 2.0f};
    bouncer.mass = 1.0f;
    bouncer.life = 1.0f;

    FractureShard short_lived{};
    short_lived.id = 2u;
    short_lived.pos = {1.0f, 5.0f, 0.0f};
    short_lived.life = 0.05f;

    shards.push_back(bouncer);
    shards.push_back(short_lived);

    // Non-positive dt is a no-op.
    step_debris(shards, 0.0f, -18.0f, 0.0f, 0.5f);
    CHECK(shards.size() == 2u);
    CHECK(shards[0].pos.y == 0.2f);

    // First step triggers floor bounce on shard 1.
    step_debris(shards, 0.02f, -18.0f, 0.0f, 0.5f);
    CHECK(shards.size() == 2u);
    CHECK(shards[0].pos.y >= 0.25f);
    CHECK(shards[0].vel.y > 0.0f);
    CHECK(std::fabs(shards[0].vel.x) < 5.0f);
    CHECK(std::fabs(shards[0].vel.z) < 4.0f);

    // Advance until shard 2 expires but shard 1 remains.
    step_debris(shards, 0.05f, -18.0f, 0.0f, 0.5f);
    CHECK(shards.size() == 1u);
    CHECK(shards[0].id == 1u);

    // Advance past shard 1's lifetime.
    for (int i = 0; i < 60; ++i) {
        step_debris(shards, 0.02f, -18.0f, 0.0f, 0.5f);
    }
    CHECK(shards.empty());

    // Non-finite horizontal velocities (vel.x, vel.z) are sanitized before integrating pos.
    const geai::f32 qnan = std::numeric_limits<geai::f32>::quiet_NaN();
    const geai::f32 inf = std::numeric_limits<geai::f32>::infinity();
    FractureShard bad_vel{};
    bad_vel.id = 9u;
    bad_vel.pos = {1.5f, 3.0f, -2.5f};
    bad_vel.vel = {qnan, 0.0f, inf};
    bad_vel.half_extents = {0.2f, 0.2f, 0.2f};
    bad_vel.life = 1.0f;
    shards.push_back(bad_vel);

    step_debris(shards, 0.05f, -18.0f, 0.0f, 0.35f);
    CHECK(shards.size() == 1u);
    CHECK(is_finite_shard(shards[0]));
    CHECK(shards[0].vel.x == 0.0f);
    CHECK(shards[0].vel.z == 0.0f);
    CHECK(shards[0].pos.x == 1.5f);
    CHECK(shards[0].pos.z == -2.5f);
}

void test_surface_material_profiles() {
    using namespace geai::destruct;

    constexpr SurfaceMaterial kAllMaterials[] = {
        SurfaceMaterial::Concrete,
        SurfaceMaterial::Metal,
        SurfaceMaterial::Wood,
        SurfaceMaterial::Grass,
        SurfaceMaterial::Water,
        SurfaceMaterial::Sand,
        SurfaceMaterial::Glass,
        SurfaceMaterial::Snow,
    };

    for (SurfaceMaterial mat : kAllMaterials) {
        const AcousticProfile p = surface_profile(mat);
        CHECK(p.tag != nullptr);
        CHECK(std::strlen(p.tag) > 0u);
        CHECK(p.footstep_gain > 0.0f && p.footstep_gain <= 1.0f);
        CHECK(p.pitch_min > 0.0f && p.pitch_min <= p.pitch_max);
        CHECK(p.reflection_coeff >= 0.0f && p.reflection_coeff <= 1.0f);
        CHECK(p.impact_spark_prob >= 0.0f && p.impact_spark_prob <= 1.0f);
    }

    const AcousticProfile metal = surface_profile(SurfaceMaterial::Metal);
    const AcousticProfile grass = surface_profile(SurfaceMaterial::Grass);
    const AcousticProfile wood = surface_profile(SurfaceMaterial::Wood);
    CHECK(metal.reflection_coeff > grass.reflection_coeff);
    CHECK(metal.impact_spark_prob > wood.impact_spark_prob);
    CHECK(std::strcmp(surface_profile(SurfaceMaterial::Glass).tag, "glass") == 0);
    CHECK(std::strcmp(surface_profile(SurfaceMaterial::Snow).tag, "snow") == 0);
}

void test_reverb_zone_priority() {
    using namespace geai::destruct;

    const std::vector<ReverbZone> zones = {
        {10u, {-20.0f, -5.0f, -20.0f}, {20.0f, 15.0f, 20.0f}, 0.8f, 0.30f, 0.4f, 1},
        {20u, {-5.0f, 0.0f, -5.0f}, {5.0f, 6.0f, 5.0f}, 0.4f, 0.55f, 0.2f, 5},
        {15u, {-5.0f, 0.0f, -5.0f}, {5.0f, 6.0f, 5.0f}, 0.6f, 0.45f, 0.3f, 5},
        {30u, {10.0f, 0.0f, 10.0f}, {15.0f, 5.0f, 15.0f}, 0.2f, 0.10f, 0.8f, 2},
    };

    ReverbZone out{};

    // Outside all zones.
    CHECK(!query_reverb_zone(zones, {100.0f, 0.0f, 0.0f}, out));

    // Inside only outer zone.
    CHECK(query_reverb_zone(zones, {-10.0f, 1.0f, 0.0f}, out));
    CHECK(out.id == 10u);

    // Inside overlapping zones: highest priority (5) wins, tie broken by lowest id (15 < 20).
    CHECK(query_reverb_zone(zones, {0.0f, 2.0f, 0.0f}, out));
    CHECK(out.priority == 5);
    CHECK(out.id == 15u);

    // Non-finite listener pos returns false.
    const geai::f32 qnan = std::numeric_limits<geai::f32>::quiet_NaN();
    CHECK(!query_reverb_zone(zones, {qnan, 0.0f, 0.0f}, out));
}

}  // namespace

int main() {
    test_fracture_determinism_and_mass_conservation();
    test_fracture_radial_dispersion_and_nan_safety();
    test_step_debris_bounce_and_expiration();
    test_surface_material_profiles();
    test_reverb_zone_priority();
    return ::test::finish("test_destruction_acoustics");
}
