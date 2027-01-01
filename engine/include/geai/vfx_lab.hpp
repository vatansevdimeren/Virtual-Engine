#pragma once

#include "geai/json.hpp"
#include "geai/module_api.h"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace geai::vfx {

// ============================================================================
// Declarative Particle / VFX Lab (vfx.json)
// ============================================================================
// Pure C++20, zero third-party dependencies, deterministic xorshift32 sim.
// Shares the engine's exact GeaiParticleEmitter3DDesc contract so recipes
// authored and visually verified in `geai_agent vfx-preview` drop straight
// into live ABI v5.6 gameplay DLLs.
// ============================================================================

inline constexpr u32 kMaxVfxEmitters = 32u;
inline constexpr u32 kMaxVfxParticles = 8192u;
inline constexpr f32 kMaxVfxDurationSec = 30.0f;
inline constexpr f32 kPi = 3.14159265359f;
inline constexpr f32 kDegToRad = kPi / 180.0f;

enum class MeshKind : u8 {
    Billboard = 0u,
    Cube = 1u,
    Sphere = 2u,
    Cone = 3u,
    Torus = 4u,
};

inline bool parse_mesh_kind(std::string_view text, MeshKind& out) noexcept {
    if (text == "billboard") { out = MeshKind::Billboard; return true; }
    if (text == "cube") { out = MeshKind::Cube; return true; }
    if (text == "sphere") { out = MeshKind::Sphere; return true; }
    if (text == "cone") { out = MeshKind::Cone; return true; }
    if (text == "torus") { out = MeshKind::Torus; return true; }
    return false;
}

inline const char* mesh_kind_name(MeshKind kind) noexcept {
    switch (kind) {
        case MeshKind::Billboard: return "billboard";
        case MeshKind::Cube: return "cube";
        case MeshKind::Sphere: return "sphere";
        case MeshKind::Cone: return "cone";
        case MeshKind::Torus: return "torus";
    }
    return "billboard";
}

inline bool is_valid_backdrop(std::string_view name) noexcept {
    return name == "dark_studio" ||
           name == "neutral_studio" ||
           name == "outdoor_day" ||
           name == "neon_night";
}

struct CameraSpec {
    f32 pos[3] = {0.0f, 2.2f, -6.0f};
    f32 target[3] = {0.0f, 1.0f, 0.0f};
    f32 fov_deg = 48.0f;
};

struct PostProcessSpec {
    bool enable_bloom = true;
    f32 bloom_threshold = 0.75f;
    f32 bloom_intensity = 0.65f;
    f32 exposure = 1.15f;
};

struct VfxEmitterSpec {
    std::string name = "emitter";
    std::string mesh_kind = "billboard";
    f32 pos[3] = {0.0f, 0.25f, 0.0f};
    f32 dir[3] = {0.0f, 1.0f, 0.0f};
    f32 spread_deg = 30.0f;
    f32 speed_min = 1.0f;
    f32 speed_max = 3.0f;
    f32 life_min = 0.5f;
    f32 life_max = 1.2f;
    f32 size_start = 0.35f;
    f32 size_end = 0.05f;
    f32 gravity_y = 0.0f;
    f32 drag = 0.0f;
    f32 turbulence = 0.0f;
    f32 start_color[4] = {1.0f, 0.85f, 0.35f, 1.0f};
    f32 end_color[4] = {1.0f, 0.25f, 0.05f, 0.0f};
    f32 emit_rate = 40.0f;
    u32 burst_count = 0u;
    f32 burst_time_sec = 0.0f;
    bool additive = true;
    f32 emissive = 1.2f;
};

struct VfxRecipe {
    std::string name = "untitled_vfx";
    f32 duration_sec = 2.0f;
    u32 seed = 1337u;
    std::string backdrop = "dark_studio";
    CameraSpec camera{};
    PostProcessSpec post_process{};
    std::vector<VfxEmitterSpec> emitters;
};

struct ValidationReport {
    bool ok = false;
    u32 emitter_count = 0u;
    u32 estimated_peak_particles = 0u;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

// 1-to-1 conversion from VFX Lab emitter recipe to ABI v5.6 runtime emitter descriptor.
inline GeaiParticleEmitter3DDesc to_abi_emitter_desc(const VfxEmitterSpec& e,
                                                     u32 texture_id = 0u,
                                                     u32 mesh_id = 0xFFFFFFFFu) noexcept {
    GeaiParticleEmitter3DDesc out{};
    out.x = e.pos[0];
    out.y = e.pos[1];
    out.z = e.pos[2];
    out.dir_x = e.dir[0];
    out.dir_y = e.dir[1];
    out.dir_z = e.dir[2];
    out.spread_rad = std::clamp(e.spread_deg, 0.0f, 180.0f) * kDegToRad;
    out.speed_min = e.speed_min;
    out.speed_max = e.speed_max;
    out.life_min = e.life_min;
    out.life_max = e.life_max;
    out.size_start = e.size_start;
    out.size_end = e.size_end;
    out.gravity_y = e.gravity_y;
    out.start_r = e.start_color[0];
    out.start_g = e.start_color[1];
    out.start_b = e.start_color[2];
    out.start_a = e.start_color[3];
    out.end_r = e.end_color[0];
    out.end_g = e.end_color[1];
    out.end_b = e.end_color[2];
    out.end_a = e.end_color[3];
    out.emit_rate = std::max(e.emit_rate, 0.0f);
    out.texture_id = texture_id;
    out.blend_mode = e.additive ? static_cast<u32>(GEAI_BLEND_ADDITIVE) : static_cast<u32>(GEAI_BLEND_ALPHA);
    out.mesh_id = mesh_id;
    return out;
}

namespace detail {

inline bool read_f32(const json::Value& v, f32& out) noexcept {
    if (!v.is_number()) return false;
    const f64 d = v.as_number();
    if (!std::isfinite(d)) return false;
    out = static_cast<f32>(d);
    return true;
}

inline void read_opt_f32(const json::Value& obj,
                         std::string_view key,
                         f32& out,
                         std::vector<std::string>& errs,
                         const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!read_f32(*v, out)) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be a finite number");
    }
}

inline void read_opt_u32(const json::Value& obj,
                         std::string_view key,
                         u32& out,
                         std::vector<std::string>& errs,
                         const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!v->is_number()) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be a non-negative integer");
        return;
    }
    const f64 d = v->as_number();
    if (!std::isfinite(d) || d < 0.0 || d > 4294967295.0) {
        errs.push_back(ctx + ": '" + std::string(key) + "' is out of uint32 range");
        return;
    }
    out = static_cast<u32>(d);
}

inline void read_opt_bool(const json::Value& obj,
                          std::string_view key,
                          bool& out,
                          std::vector<std::string>& errs,
                          const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!v->is_bool()) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be a boolean");
        return;
    }
    out = v->as_bool();
}

inline void read_opt_str(const json::Value& obj,
                         std::string_view key,
                         std::string& out,
                         std::vector<std::string>& errs,
                         const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!v->is_string()) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be a string");
        return;
    }
    out = std::string(v->as_string());
}

template <usize N>
inline void read_vec(const json::Value& obj,
                     std::string_view key,
                     f32 (&out)[N],
                     std::vector<std::string>& errs,
                     const std::string& ctx) {
    const auto* v = obj.find(key);
    if (v == nullptr) return;
    if (!v->is_array() || v->size() != N) {
        errs.push_back(ctx + ": '" + std::string(key) + "' must be array of " + std::to_string(N) + " numbers");
        return;
    }
    for (usize i = 0u; i < N; ++i) {
        if (!read_f32((*v)[i], out[i])) {
            errs.push_back(ctx + ": '" + std::string(key) + "' has non-finite value");
            return;
        }
    }
}

inline u32 xorshift32(u32& state) noexcept {
    u32 x = state;
    if (x == 0u) {
        x = 0x6D2B79F5u;
    }
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    state = x;
    return x;
}

inline f32 rand_unit(u32& state) noexcept {
    return static_cast<f32>(xorshift32(state) & 0x00FFFFFFu) / static_cast<f32>(0x01000000u);
}

inline f32 lerp(f32 a, f32 b, f32 t) noexcept {
    return a + (b - a) * t;
}

inline u64 hash_f32(u64 h, f32 val) noexcept {
    const f32 canon = (val == 0.0f) ? 0.0f : val;
    return fnv1a_64_value(h, canon);
}

inline bool finite_f32(f32 v) noexcept {
    return std::isfinite(v);
}

inline bool finite_vec3(const f32 (&v)[3]) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline bool finite_vec4(const f32 (&v)[4]) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]);
}

}  // namespace detail

inline bool parse_vfx_json(std::string_view text,
                           VfxRecipe& out,
                           std::vector<std::string>& out_errors) {
    out = VfxRecipe{};
    out_errors.clear();

    json::Value root;
    json::ParseError perr{};
    if (!json::parse(text, root, perr)) {
        out_errors.push_back(perr.message.empty() ? "Invalid JSON" : perr.message);
        return false;
    }
    if (!root.is_object()) {
        out_errors.push_back("root: VFX recipe must be a JSON object");
        return false;
    }

    detail::read_opt_str(root, "name", out.name, out_errors, "root");
    detail::read_opt_f32(root, "duration_sec", out.duration_sec, out_errors, "root");
    detail::read_opt_u32(root, "seed", out.seed, out_errors, "root");
    detail::read_opt_str(root, "backdrop", out.backdrop, out_errors, "root");

    if (const auto* cam = root.find("camera")) {
        if (!cam->is_object()) {
            out_errors.push_back("camera: must be a JSON object");
        } else {
            detail::read_vec(*cam, "pos", out.camera.pos, out_errors, "camera");
            detail::read_vec(*cam, "target", out.camera.target, out_errors, "camera");
            detail::read_opt_f32(*cam, "fov_deg", out.camera.fov_deg, out_errors, "camera");
        }
    }

    if (const auto* pp = root.find("post_process")) {
        if (!pp->is_object()) {
            out_errors.push_back("post_process: must be a JSON object");
        } else {
            detail::read_opt_bool(*pp, "enable_bloom", out.post_process.enable_bloom, out_errors, "post_process");
            detail::read_opt_f32(*pp, "bloom_threshold", out.post_process.bloom_threshold, out_errors, "post_process");
            detail::read_opt_f32(*pp, "bloom_intensity", out.post_process.bloom_intensity, out_errors, "post_process");
            detail::read_opt_f32(*pp, "exposure", out.post_process.exposure, out_errors, "post_process");
        }
    }

    if (const auto* emitters = root.find("emitters")) {
        if (!emitters->is_array()) {
            out_errors.push_back("emitters: must be a JSON array");
        } else {
            out.emitters.reserve(emitters->size());
            for (usize i = 0u; i < emitters->size(); ++i) {
                const json::Value& item = (*emitters)[i];
                const std::string ctx = "emitters[" + std::to_string(i) + "]";
                if (!item.is_object()) {
                    out_errors.push_back(ctx + ": must be a JSON object");
                    continue;
                }
                VfxEmitterSpec spec{};
                spec.name = "emitter_" + std::to_string(i);
                detail::read_opt_str(item, "name", spec.name, out_errors, ctx);
                detail::read_opt_str(item, "mesh_kind", spec.mesh_kind, out_errors, ctx);
                detail::read_vec(item, "pos", spec.pos, out_errors, ctx);
                detail::read_vec(item, "dir", spec.dir, out_errors, ctx);
                detail::read_opt_f32(item, "spread_deg", spec.spread_deg, out_errors, ctx);
                detail::read_opt_f32(item, "speed_min", spec.speed_min, out_errors, ctx);
                detail::read_opt_f32(item, "speed_max", spec.speed_max, out_errors, ctx);
                detail::read_opt_f32(item, "life_min", spec.life_min, out_errors, ctx);
                detail::read_opt_f32(item, "life_max", spec.life_max, out_errors, ctx);
                detail::read_opt_f32(item, "size_start", spec.size_start, out_errors, ctx);
                detail::read_opt_f32(item, "size_end", spec.size_end, out_errors, ctx);
                detail::read_opt_f32(item, "gravity_y", spec.gravity_y, out_errors, ctx);
                detail::read_opt_f32(item, "drag", spec.drag, out_errors, ctx);
                detail::read_opt_f32(item, "turbulence", spec.turbulence, out_errors, ctx);
                detail::read_vec(item, "start_color", spec.start_color, out_errors, ctx);
                detail::read_vec(item, "end_color", spec.end_color, out_errors, ctx);
                detail::read_opt_f32(item, "emit_rate", spec.emit_rate, out_errors, ctx);
                detail::read_opt_u32(item, "burst_count", spec.burst_count, out_errors, ctx);
                detail::read_opt_f32(item, "burst_time_sec", spec.burst_time_sec, out_errors, ctx);
                detail::read_opt_bool(item, "additive", spec.additive, out_errors, ctx);
                detail::read_opt_f32(item, "emissive", spec.emissive, out_errors, ctx);
                out.emitters.push_back(std::move(spec));
            }
        }
    }

    return out_errors.empty();
}

inline ValidationReport validate_vfx(const VfxRecipe& recipe) {
    ValidationReport rep{};
    rep.emitter_count = static_cast<u32>(recipe.emitters.size());

    if (!detail::finite_f32(recipe.duration_sec) ||
        recipe.duration_sec <= 0.0f ||
        recipe.duration_sec > kMaxVfxDurationSec) {
        rep.errors.push_back("duration_sec must be in (0, 30]");
    }
    if (!is_valid_backdrop(recipe.backdrop)) {
        rep.errors.push_back("backdrop must be one of: dark_studio, neutral_studio, outdoor_day, neon_night");
    }
    if (!detail::finite_vec3(recipe.camera.pos) ||
        !detail::finite_vec3(recipe.camera.target) ||
        !detail::finite_f32(recipe.camera.fov_deg) ||
        recipe.camera.fov_deg < 10.0f || recipe.camera.fov_deg > 120.0f) {
        rep.errors.push_back("camera values must be finite and fov_deg in [10, 120]");
    }
    if (!detail::finite_f32(recipe.post_process.bloom_threshold) ||
        !detail::finite_f32(recipe.post_process.bloom_intensity) ||
        !detail::finite_f32(recipe.post_process.exposure) ||
        recipe.post_process.exposure <= 0.0f) {
        rep.errors.push_back("post_process values must be finite and exposure > 0");
    }

    if (recipe.emitters.empty()) {
        rep.errors.push_back("emitters must contain at least 1 emitter");
    } else if (recipe.emitters.size() > kMaxVfxEmitters) {
        rep.errors.push_back("emitter count exceeds budget (" + std::to_string(kMaxVfxEmitters) + ")");
    }

    f64 est_peak = 0.0;
    for (usize idx = 0u; idx < recipe.emitters.size(); ++idx) {
        const auto& em = recipe.emitters[idx];
        const std::string ctx = "emitters[" + std::to_string(idx) + "] (" + em.name + ")";

        MeshKind kind = MeshKind::Billboard;
        if (!parse_mesh_kind(em.mesh_kind, kind)) {
            rep.errors.push_back(ctx + ": invalid mesh_kind '" + em.mesh_kind + "' (billboard|cube|sphere|cone|torus)");
        }
        if (!detail::finite_vec3(em.pos) || !detail::finite_vec3(em.dir) ||
            !detail::finite_vec4(em.start_color) || !detail::finite_vec4(em.end_color)) {
            rep.errors.push_back(ctx + ": non-finite vector or color values");
        }
        if (!detail::finite_f32(em.spread_deg) || em.spread_deg < 0.0f || em.spread_deg > 180.0f) {
            rep.errors.push_back(ctx + ": spread_deg must be in [0, 180]");
        }
        if (!detail::finite_f32(em.speed_min) || !detail::finite_f32(em.speed_max) ||
            em.speed_min < 0.0f || em.speed_max < em.speed_min) {
            rep.errors.push_back(ctx + ": require speed_max >= speed_min >= 0");
        }
        if (!detail::finite_f32(em.life_min) || !detail::finite_f32(em.life_max) ||
            em.life_min <= 0.0f || em.life_max < em.life_min) {
            rep.errors.push_back(ctx + ": require life_max >= life_min > 0");
        }
        if (!detail::finite_f32(em.size_start) || !detail::finite_f32(em.size_end) ||
            em.size_start < 0.0f || em.size_end < 0.0f) {
            rep.errors.push_back(ctx + ": size_start and size_end must be >= 0");
        }
        if (!detail::finite_f32(em.gravity_y) || !detail::finite_f32(em.drag) || em.drag < 0.0f ||
            !detail::finite_f32(em.turbulence) || em.turbulence < 0.0f ||
            !detail::finite_f32(em.emissive) || em.emissive < 0.0f) {
            rep.errors.push_back(ctx + ": gravity_y/drag/turbulence/emissive invalid");
        }
        if (!detail::finite_f32(em.emit_rate) || em.emit_rate < 0.0f) {
            rep.errors.push_back(ctx + ": emit_rate must be >= 0");
        }
        if (!detail::finite_f32(em.burst_time_sec) || em.burst_time_sec < 0.0f) {
            rep.errors.push_back(ctx + ": burst_time_sec must be >= 0");
        }
        if (em.emit_rate == 0.0f && em.burst_count == 0u) {
            rep.warnings.push_back(ctx + ": both emit_rate and burst_count are 0 (silent emitter)");
        }
        if (em.size_start == 0.0f && em.size_end == 0.0f) {
            rep.warnings.push_back(ctx + ": both size_start and size_end are 0 (invisible particles)");
        }
        if (em.burst_time_sec > recipe.duration_sec && em.burst_count > 0u) {
            rep.warnings.push_back(ctx + ": burst_time_sec exceeds duration_sec");
        }

        const f64 max_life = static_cast<f64>(std::max(0.0f, em.life_max));
        est_peak += static_cast<f64>(em.emit_rate) * max_life + static_cast<f64>(em.burst_count);
    }

    rep.estimated_peak_particles = static_cast<u32>(std::min<f64>(est_peak, 1000000.0));
    if (est_peak > static_cast<f64>(kMaxVfxParticles)) {
        rep.warnings.push_back("estimated_peak_particles (" + std::to_string(rep.estimated_peak_particles) +
                               ") exceeds runtime cap (" + std::to_string(kMaxVfxParticles) + ")");
    }

    rep.ok = rep.errors.empty();
    return rep;
}

// ============================================================================
// Deterministic CPU Particle Simulator (matches host_bridge cone sampling)
// ============================================================================

struct ParticleInstance {
    f32 px = 0.0f, py = 0.0f, pz = 0.0f;
    f32 vx = 0.0f, vy = 0.0f, vz = 0.0f;
    f32 rx = 0.0f, ry = 0.0f, rz = 0.0f;
    f32 avx = 0.0f, avy = 0.0f, avz = 0.0f;
    f32 age = 0.0f;
    f32 max_life = 1.0f;
    f32 size_start = 0.25f;
    f32 size_end = 0.0f;
    f32 gravity_y = 0.0f;
    f32 drag = 0.0f;
    f32 turbulence = 0.0f;
    f32 start_rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    f32 end_rgba[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    f32 emissive = 1.0f;
    bool additive = true;
    u8 mesh_kind_id = 0u;
    u32 phase_seed = 1u;
};

class VfxSimulation {
public:
    void init(const VfxRecipe& recipe) {
        recipe_ = recipe;
        sim_time_ = 0.0f;
        peak_particles_ = 0u;
        particles_.clear();
        emitters_.clear();
        emitters_.reserve(recipe.emitters.size());

        for (u32 idx = 0u; idx < static_cast<u32>(recipe.emitters.size()); ++idx) {
            EmitterState st{};
            st.spec = recipe.emitters[idx];
            MeshKind kind = MeshKind::Billboard;
            (void)parse_mesh_kind(st.spec.mesh_kind, kind);
            st.mesh_kind_id = static_cast<u8>(kind);
            st.rng_state = 0x9E3779B9u ^ (recipe.seed * 0x85EBCA6Bu) ^ ((idx + 1u) * 0xC2B2AE35u);
            st.emit_accum = 0.0f;
            st.burst_fired = false;
            emitters_.push_back(std::move(st));
        }
    }

    void step(f32 dt) {
        if (!std::isfinite(dt) || dt <= 0.0f) {
            return;
        }
        const f32 clamped_dt = std::clamp(dt, 0.0f, 0.1f);
        sim_time_ += clamped_dt;

        for (auto& em : emitters_) {
            if (!em.burst_fired && em.spec.burst_count > 0u && sim_time_ >= em.spec.burst_time_sec) {
                em.burst_fired = true;
                for (u32 n = 0u; n < em.spec.burst_count && particles_.size() < kMaxVfxParticles; ++n) {
                    spawn_from(em);
                }
            }
            if (em.spec.emit_rate > 0.0f) {
                em.emit_accum += em.spec.emit_rate * clamped_dt;
                while (em.emit_accum >= 1.0f && particles_.size() < kMaxVfxParticles) {
                    em.emit_accum -= 1.0f;
                    spawn_from(em);
                }
                if (em.emit_accum >= 1.0f) {
                    em.emit_accum = std::fmod(em.emit_accum, 1.0f);
                }
            }
        }

        usize write_idx = 0u;
        for (usize read_idx = 0u; read_idx < particles_.size(); ++read_idx) {
            ParticleInstance p = particles_[read_idx];
            p.age += clamped_dt;
            if (p.age >= p.max_life) {
                continue;
            }
            p.vy += p.gravity_y * clamped_dt;
            if (p.turbulence > 0.0f) {
                const f32 phase = static_cast<f32>(p.phase_seed & 0xFFFFu) * 0.01f + p.age * 7.5f;
                p.vx += std::sin(phase) * p.turbulence * clamped_dt;
                p.vz += std::cos(phase * 1.31f) * p.turbulence * clamped_dt;
            }
            if (p.drag > 0.0f) {
                const f32 damp = std::clamp(1.0f - p.drag * clamped_dt, 0.0f, 1.0f);
                p.vx *= damp;
                p.vy *= damp;
                p.vz *= damp;
            }
            p.px += p.vx * clamped_dt;
            p.py += p.vy * clamped_dt;
            p.pz += p.vz * clamped_dt;
            p.rx += p.avx * clamped_dt;
            p.ry += p.avy * clamped_dt;
            p.rz += p.avz * clamped_dt;
            particles_[write_idx++] = p;
        }
        particles_.resize(write_idx);

        if (particles_.size() > peak_particles_) {
            peak_particles_ = static_cast<u32>(particles_.size());
        }
    }

    const std::vector<ParticleInstance>& particles() const noexcept { return particles_; }
    f32 sim_time() const noexcept { return sim_time_; }
    u32 peak_particles() const noexcept { return peak_particles_; }
    const VfxRecipe& recipe() const noexcept { return recipe_; }

    u64 state_hash() const noexcept {
        u64 h = kFnv1aOffsetBasis64;
        h = fnv1a_64_value(h, static_cast<u32>(particles_.size()));
        h = detail::hash_f32(h, sim_time_);
        for (const auto& p : particles_) {
            h = detail::hash_f32(h, p.px);
            h = detail::hash_f32(h, p.py);
            h = detail::hash_f32(h, p.pz);
            h = detail::hash_f32(h, p.vx);
            h = detail::hash_f32(h, p.vy);
            h = detail::hash_f32(h, p.vz);
            h = detail::hash_f32(h, p.age);
            h = fnv1a_64_value(h, p.mesh_kind_id);
        }
        return h;
    }

private:
    struct EmitterState {
        VfxEmitterSpec spec;
        u8 mesh_kind_id = 0u;
        u32 rng_state = 1u;
        f32 emit_accum = 0.0f;
        bool burst_fired = false;
    };

    void spawn_from(EmitterState& em) {
        const auto& s = em.spec;
        f32 dx = s.dir[0];
        f32 dy = s.dir[1];
        f32 dz = s.dir[2];
        const f32 len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (len > 1e-6f) {
            const f32 inv = 1.0f / len;
            dx *= inv;
            dy *= inv;
            dz *= inv;
        } else {
            dx = 0.0f;
            dy = 1.0f;
            dz = 0.0f;
        }

        const f32 ref_x = (std::fabs(dy) > 0.9f) ? 1.0f : 0.0f;
        const f32 ref_y = (std::fabs(dy) > 0.9f) ? 0.0f : 1.0f;
        f32 tx = ref_y * dz;
        f32 ty = -ref_x * dz;
        f32 tz = ref_x * dy - ref_y * dx;
        const f32 t_len = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (t_len > 1e-6f) {
            const f32 inv_t = 1.0f / t_len;
            tx *= inv_t;
            ty *= inv_t;
            tz *= inv_t;
        }
        const f32 bx = dy * tz - dz * ty;
        const f32 by = dz * tx - dx * tz;
        const f32 bz = dx * ty - dy * tx;

        const f32 spread = std::clamp(s.spread_deg, 0.0f, 180.0f) * kDegToRad;
        const f32 cos_max = std::cos(spread);
        const f32 cos_theta = detail::lerp(cos_max, 1.0f, detail::rand_unit(em.rng_state));
        const f32 sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
        const f32 phi = detail::rand_unit(em.rng_state) * (2.0f * kPi);
        const f32 cphi = std::cos(phi);
        const f32 sphi = std::sin(phi);

        const f32 vx_dir = dx * cos_theta + (tx * cphi + bx * sphi) * sin_theta;
        const f32 vy_dir = dy * cos_theta + (ty * cphi + by * sphi) * sin_theta;
        const f32 vz_dir = dz * cos_theta + (tz * cphi + bz * sphi) * sin_theta;

        const f32 speed_lo = std::min(s.speed_min, s.speed_max);
        const f32 speed_hi = std::max(s.speed_min, s.speed_max);
        const f32 speed = detail::lerp(speed_lo, speed_hi, detail::rand_unit(em.rng_state));

        const f32 life_lo = std::max(0.01f, std::min(s.life_min, s.life_max));
        const f32 life_hi = std::max(life_lo, std::max(s.life_min, s.life_max));
        const f32 max_life = detail::lerp(life_lo, life_hi, detail::rand_unit(em.rng_state));

        ParticleInstance p{};
        p.px = s.pos[0];
        p.py = s.pos[1];
        p.pz = s.pos[2];
        p.vx = vx_dir * speed;
        p.vy = vy_dir * speed;
        p.vz = vz_dir * speed;
        if (em.mesh_kind_id != 0u) {
            p.avx = (detail::rand_unit(em.rng_state) * 2.0f - 1.0f) * 6.5f;
            p.avy = (detail::rand_unit(em.rng_state) * 2.0f - 1.0f) * 6.5f;
            p.avz = (detail::rand_unit(em.rng_state) * 2.0f - 1.0f) * 6.5f;
        }
        p.age = 0.0f;
        p.max_life = max_life;
        p.size_start = std::max(0.0f, s.size_start);
        p.size_end = std::max(0.0f, s.size_end);
        p.gravity_y = s.gravity_y;
        p.drag = std::max(0.0f, s.drag);
        p.turbulence = std::max(0.0f, s.turbulence);
        for (usize c = 0u; c < 4u; ++c) {
            p.start_rgba[c] = s.start_color[c];
            p.end_rgba[c] = s.end_color[c];
        }
        p.emissive = s.emissive;
        p.additive = s.additive;
        p.mesh_kind_id = em.mesh_kind_id;
        p.phase_seed = detail::xorshift32(em.rng_state);
        particles_.push_back(p);
    }

    VfxRecipe recipe_{};
    std::vector<EmitterState> emitters_;
    std::vector<ParticleInstance> particles_;
    f32 sim_time_ = 0.0f;
    u32 peak_particles_ = 0u;
};

// ============================================================================
// Built-In Multi-Layer VFX Starter Presets
// ============================================================================

inline bool build_preset_json(std::string_view preset_name, std::string& out_json) {
    if (preset_name == "fire") {
        out_json = R"({
  "name": "campfire_flame",
  "duration_sec": 2.0,
  "seed": 1337,
  "backdrop": "dark_studio",
  "camera": { "pos": [0.0, 2.0, -5.2], "target": [0.0, 1.15, 0.0], "fov_deg": 48.0 },
  "post_process": { "enable_bloom": true, "bloom_threshold": 0.82, "bloom_intensity": 0.55, "exposure": 1.05 },
  "emitters": [
    {
      "name": "core_flame",
      "mesh_kind": "billboard",
      "pos": [0.0, 0.25, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 20.0,
      "speed_min": 1.4,
      "speed_max": 2.6,
      "life_min": 0.45,
      "life_max": 0.85,
      "size_start": 0.64,
      "size_end": 0.10,
      "gravity_y": 1.1,
      "drag": 0.8,
      "turbulence": 1.8,
      "start_color": [1.0, 0.52, 0.08, 0.34],
      "end_color": [0.85, 0.08, 0.01, 0.0],
      "emit_rate": 46.0,
      "additive": true,
      "emissive": 0.42
    },
    {
      "name": "embers",
      "mesh_kind": "cube",
      "pos": [0.0, 0.4, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 34.0,
      "speed_min": 2.0,
      "speed_max": 4.2,
      "life_min": 0.8,
      "life_max": 1.6,
      "size_start": 0.09,
      "size_end": 0.02,
      "gravity_y": 0.4,
      "drag": 0.35,
      "turbulence": 2.8,
      "start_color": [1.0, 0.65, 0.12, 1.0],
      "end_color": [0.9, 0.12, 0.02, 0.0],
      "emit_rate": 24.0,
      "additive": true,
      "emissive": 1.4
    },
    {
      "name": "smoke_plume",
      "mesh_kind": "billboard",
      "pos": [0.0, 0.95, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 24.0,
      "speed_min": 0.9,
      "speed_max": 1.5,
      "life_min": 1.1,
      "life_max": 1.9,
      "size_start": 0.55,
      "size_end": 1.25,
      "gravity_y": 0.25,
      "drag": 0.5,
      "turbulence": 1.2,
      "start_color": [0.32, 0.28, 0.26, 0.42],
      "end_color": [0.16, 0.16, 0.18, 0.0],
      "emit_rate": 16.0,
      "additive": false,
      "emissive": 0.0
    }
  ]
}
)";
        return true;
    }

    if (preset_name == "explosion") {
        out_json = R"({
  "name": "plasma_explosion",
  "duration_sec": 1.8,
  "seed": 4242,
  "backdrop": "dark_studio",
  "camera": { "pos": [0.0, 2.4, -7.2], "target": [0.0, 1.1, 0.0], "fov_deg": 50.0 },
  "post_process": { "enable_bloom": true, "bloom_threshold": 0.82, "bloom_intensity": 0.58, "exposure": 1.05 },
  "emitters": [
    {
      "name": "flash_core",
      "mesh_kind": "billboard",
      "pos": [0.0, 0.9, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 180.0,
      "speed_min": 0.4,
      "speed_max": 2.2,
      "life_min": 0.22,
      "life_max": 0.42,
      "size_start": 0.95,
      "size_end": 1.85,
      "gravity_y": 0.0,
      "drag": 2.5,
      "start_color": [1.0, 0.62, 0.14, 0.26],
      "end_color": [0.95, 0.14, 0.02, 0.0],
      "emit_rate": 0.0,
      "burst_count": 20,
      "burst_time_sec": 0.05,
      "additive": true,
      "emissive": 0.48
    },
    {
      "name": "fireball",
      "mesh_kind": "sphere",
      "pos": [0.0, 0.85, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 180.0,
      "speed_min": 2.0,
      "speed_max": 5.5,
      "life_min": 0.55,
      "life_max": 1.05,
      "size_start": 0.48,
      "size_end": 0.12,
      "gravity_y": -1.5,
      "drag": 1.6,
      "turbulence": 1.5,
      "start_color": [1.0, 0.58, 0.12, 1.0],
      "end_color": [0.45, 0.08, 0.02, 0.0],
      "emit_rate": 0.0,
      "burst_count": 42,
      "burst_time_sec": 0.05,
      "additive": false,
      "emissive": 1.5
    },
    {
      "name": "debris_shards",
      "mesh_kind": "cube",
      "pos": [0.0, 0.9, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 85.0,
      "speed_min": 3.5,
      "speed_max": 8.2,
      "life_min": 0.9,
      "life_max": 1.6,
      "size_start": 0.22,
      "size_end": 0.14,
      "gravity_y": -9.8,
      "drag": 0.35,
      "start_color": [0.95, 0.48, 0.18, 1.0],
      "end_color": [0.22, 0.18, 0.18, 0.8],
      "emit_rate": 0.0,
      "burst_count": 32,
      "burst_time_sec": 0.05,
      "additive": false,
      "emissive": 0.7
    },
    {
      "name": "shock_smoke",
      "mesh_kind": "billboard",
      "pos": [0.0, 0.85, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 100.0,
      "speed_min": 1.2,
      "speed_max": 3.4,
      "life_min": 0.9,
      "life_max": 1.65,
      "size_start": 0.65,
      "size_end": 1.65,
      "gravity_y": 0.6,
      "drag": 1.4,
      "turbulence": 0.9,
      "start_color": [0.42, 0.34, 0.30, 0.52],
      "end_color": [0.16, 0.16, 0.20, 0.0],
      "emit_rate": 0.0,
      "burst_count": 26,
      "burst_time_sec": 0.10,
      "additive": false,
      "emissive": 0.0
    }
  ]
}
)";
        return true;
    }

    if (preset_name == "magic_portal") {
        out_json = R"({
  "name": "arcane_portal",
  "duration_sec": 2.2,
  "seed": 7777,
  "backdrop": "neon_night",
  "camera": { "pos": [0.0, 2.1, -6.0], "target": [0.0, 1.15, 0.0], "fov_deg": 48.0 },
  "post_process": { "enable_bloom": true, "bloom_threshold": 0.80, "bloom_intensity": 0.62, "exposure": 1.05 },
  "emitters": [
    {
      "name": "ring_sparks",
      "mesh_kind": "torus",
      "pos": [0.0, 1.1, 0.0],
      "dir": [0.0, 0.0, 1.0],
      "spread_deg": 180.0,
      "speed_min": 0.5,
      "speed_max": 1.8,
      "life_min": 0.7,
      "life_max": 1.3,
      "size_start": 0.26,
      "size_end": 0.06,
      "gravity_y": 0.0,
      "drag": 0.6,
      "turbulence": 2.2,
      "start_color": [0.10, 0.90, 1.0, 1.0],
      "end_color": [0.65, 0.16, 1.0, 0.0],
      "emit_rate": 24.0,
      "additive": true,
      "emissive": 1.3
    },
    {
      "name": "arcane_mist",
      "mesh_kind": "billboard",
      "pos": [0.0, 1.0, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 140.0,
      "speed_min": 0.7,
      "speed_max": 2.2,
      "life_min": 0.7,
      "life_max": 1.3,
      "size_start": 0.42,
      "size_end": 0.88,
      "gravity_y": 0.2,
      "drag": 0.9,
      "turbulence": 2.0,
      "start_color": [0.08, 0.62, 1.0, 0.24],
      "end_color": [0.85, 0.10, 0.95, 0.0],
      "emit_rate": 28.0,
      "additive": true,
      "emissive": 0.36
    },
    {
      "name": "glyph_pulse",
      "mesh_kind": "cone",
      "pos": [0.0, 1.05, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 180.0,
      "speed_min": 1.5,
      "speed_max": 3.4,
      "life_min": 0.6,
      "life_max": 1.1,
      "size_start": 0.18,
      "size_end": 0.04,
      "gravity_y": 0.0,
      "drag": 1.1,
      "start_color": [1.0, 0.42, 0.96, 1.0],
      "end_color": [0.20, 0.95, 1.0, 0.0],
      "emit_rate": 0.0,
      "burst_count": 24,
      "burst_time_sec": 0.2,
      "additive": true,
      "emissive": 2.0
    }
  ]
}
)";
        return true;
    }

    if (preset_name == "sparks") {
        out_json = R"({
  "name": "welding_sparks",
  "duration_sec": 1.6,
  "seed": 9001,
  "backdrop": "dark_studio",
  "camera": { "pos": [0.0, 1.9, -5.8], "target": [0.0, 0.95, 0.0], "fov_deg": 48.0 },
  "post_process": { "enable_bloom": true, "bloom_threshold": 0.68, "bloom_intensity": 0.80, "exposure": 1.15 },
  "emitters": [
    {
      "name": "hot_sparks",
      "mesh_kind": "cube",
      "pos": [0.0, 0.8, 0.0],
      "dir": [0.2, 1.0, 0.0],
      "spread_deg": 52.0,
      "speed_min": 3.2,
      "speed_max": 7.4,
      "life_min": 0.45,
      "life_max": 1.1,
      "size_start": 0.09,
      "size_end": 0.02,
      "gravity_y": -9.8,
      "drag": 0.25,
      "start_color": [1.0, 0.95, 0.65, 1.0],
      "end_color": [1.0, 0.32, 0.04, 0.0],
      "emit_rate": 75.0,
      "burst_count": 30,
      "burst_time_sec": 0.05,
      "additive": true,
      "emissive": 2.6
    },
    {
      "name": "flash_glow",
      "mesh_kind": "billboard",
      "pos": [0.0, 0.8, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 180.0,
      "speed_min": 0.1,
      "speed_max": 0.5,
      "life_min": 0.12,
      "life_max": 0.28,
      "size_start": 0.58,
      "size_end": 0.18,
      "gravity_y": 0.0,
      "start_color": [1.0, 0.85, 0.45, 0.85],
      "end_color": [1.0, 0.45, 0.10, 0.0],
      "emit_rate": 24.0,
      "additive": true,
      "emissive": 1.9
    }
  ]
}
)";
        return true;
    }

    if (preset_name == "smoke") {
        out_json = R"({
  "name": "steam_vent_smoke",
  "duration_sec": 2.4,
  "seed": 2027,
  "backdrop": "neutral_studio",
  "camera": { "pos": [0.0, 2.3, -6.5], "target": [0.0, 1.35, 0.0], "fov_deg": 48.0 },
  "post_process": { "enable_bloom": false, "bloom_threshold": 0.90, "bloom_intensity": 0.20, "exposure": 1.08 },
  "emitters": [
    {
      "name": "dense_smoke",
      "mesh_kind": "billboard",
      "pos": [0.0, 0.2, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 20.0,
      "speed_min": 1.0,
      "speed_max": 2.0,
      "life_min": 1.2,
      "life_max": 2.2,
      "size_start": 0.55,
      "size_end": 1.55,
      "gravity_y": 0.35,
      "drag": 0.45,
      "turbulence": 1.4,
      "start_color": [0.76, 0.78, 0.82, 0.65],
      "end_color": [0.42, 0.44, 0.48, 0.0],
      "emit_rate": 32.0,
      "additive": false,
      "emissive": 0.0
    },
    {
      "name": "puff_spheres",
      "mesh_kind": "sphere",
      "pos": [0.0, 0.35, 0.0],
      "dir": [0.0, 1.0, 0.0],
      "spread_deg": 28.0,
      "speed_min": 1.2,
      "speed_max": 2.3,
      "life_min": 1.0,
      "life_max": 1.9,
      "size_start": 0.26,
      "size_end": 0.62,
      "gravity_y": 0.25,
      "drag": 0.6,
      "turbulence": 1.1,
      "start_color": [0.64, 0.66, 0.70, 0.72],
      "end_color": [0.35, 0.38, 0.42, 0.15],
      "emit_rate": 14.0,
      "additive": false,
      "emissive": 0.0
    }
  ]
}
)";
        return true;
    }

    out_json.clear();
    return false;
}

}  // namespace geai::vfx
