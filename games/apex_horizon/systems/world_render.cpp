// ============================================================================
// Apex Horizon 3D — System: world_render (Phase: render)
// ============================================================================
// Owns: games/apex_horizon/systems/world_render.cpp
// Reads: transform, velocity, particles, light, camera, ui
// Writes: camera, light, ui
// After: vehicle_sim
// ============================================================================

#include "../apex_horizon_state.hpp"

#include <cstdio>

namespace apex_horizon {

namespace {

struct TerrainMeshBuffers {
    float    pos[kTerrainVertCount * 3u];
    float    norm[kTerrainVertCount * 3u];
    float    uv[kTerrainVertCount * 2u];
    float    col[kTerrainVertCount * 4u];
    uint32_t indices[kTerrainIndexCount];
};

uint32_t build_terrain_mesh(GeaiHostContext* ctx) noexcept {
    if (!ctx || !ctx->create_mesh_3d) return 0u;

    TerrainMeshBuffers buf{};
    const float step = (kTerrainHalfExtent * 2.0f) / static_cast<float>(kTerrainGrid - 1u);

    for (uint32_t iz = 0u; iz < kTerrainGrid; ++iz) {
        for (uint32_t ix = 0u; ix < kTerrainGrid; ++ix) {
            const uint32_t v = iz * kTerrainGrid + ix;
            const float x = -kTerrainHalfExtent + static_cast<float>(ix) * step;
            const float z = -kTerrainHalfExtent + static_cast<float>(iz) * step;
            const float y = terrain_height(x, z);

            float nx = 0.0f;
            float ny = 1.0f;
            float nz = 0.0f;
            terrain_normal(x, z, nx, ny, nz);

            buf.pos[v * 3u + 0u] = x;
            buf.pos[v * 3u + 1u] = y;
            buf.pos[v * 3u + 2u] = z;

            buf.norm[v * 3u + 0u] = nx;
            buf.norm[v * 3u + 1u] = ny;
            buf.norm[v * 3u + 2u] = nz;

            buf.uv[v * 2u + 0u] = static_cast<float>(ix) / static_cast<float>(kTerrainGrid - 1u) * 8.0f;
            buf.uv[v * 2u + 1u] = static_cast<float>(iz) / static_cast<float>(kTerrainGrid - 1u) * 8.0f;

            // Biome vertex coloring:
            // - Warm desert sand in valley floors
            // - Rich terracotta rock on steep slopes
            // - Alpine / sage grass on elevated ridges
            const float slope = clampf(1.0f - ny, 0.0f, 1.0f);
            const float rock_blend = clampf((slope - 0.06f) * 4.5f, 0.0f, 1.0f);
            const float grass_blend = clampf((y - 1.6f) * 0.34f, 0.0f, 1.0f) * (1.0f - rock_blend * 0.7f);

            // Base desert sand
            float cr = 0.84f;
            float cg = 0.69f;
            float cb = 0.45f;

            // Slight darker tire track hint along winding valley road
            const float road_center_x = 4.5f * std::sin(z * 0.09f);
            const float road_d = std::fabs(x - road_center_x);
            if (road_d < 3.6f) {
                const float r_mask = 1.0f - (road_d / 3.6f);
                cr = lerpf(cr, 0.66f, r_mask * 0.42f);
                cg = lerpf(cg, 0.53f, r_mask * 0.42f);
                cb = lerpf(cb, 0.37f, r_mask * 0.42f);
            }

            // Blend alpine grass on ridges
            cr = lerpf(cr, 0.28f, grass_blend);
            cg = lerpf(cg, 0.48f, grass_blend);
            cb = lerpf(cb, 0.24f, grass_blend);

            // Blend terracotta canyon rock on slopes
            cr = lerpf(cr, 0.66f, rock_blend);
            cg = lerpf(cg, 0.33f, rock_blend);
            cb = lerpf(cb, 0.21f, rock_blend);

            buf.col[v * 4u + 0u] = cr;
            buf.col[v * 4u + 1u] = cg;
            buf.col[v * 4u + 2u] = cb;
            buf.col[v * 4u + 3u] = 1.0f;
        }
    }

    uint32_t idx = 0u;
    for (uint32_t iz = 0u; iz < kTerrainGrid - 1u; ++iz) {
        for (uint32_t ix = 0u; ix < kTerrainGrid - 1u; ++ix) {
            const uint32_t v00 = iz * kTerrainGrid + ix;
            const uint32_t v10 = v00 + 1u;
            const uint32_t v01 = v00 + kTerrainGrid;
            const uint32_t v11 = v01 + 1u;

            buf.indices[idx++] = v00;
            buf.indices[idx++] = v01;
            buf.indices[idx++] = v10;

            buf.indices[idx++] = v10;
            buf.indices[idx++] = v01;
            buf.indices[idx++] = v11;
        }
    }

    return ctx->create_mesh_3d(ctx->render_user,
                               buf.pos,
                               buf.norm,
                               buf.uv,
                               buf.col,
                               kTerrainVertCount,
                               buf.indices,
                               kTerrainIndexCount);
}

Mat4 make_rover_local_to_world(const ApexHorizonState& s,
                               float sx, float sy, float sz,
                               float local_rx, float local_ry, float local_rz,
                               float lx, float ly, float lz) noexcept {
    Mat4 m = mat4_srt(sx, sy, sz, local_rx, local_ry, local_rz, lx, ly, lz);
    m = mat4_mul(m, mat4_rotation_z(s.rover_roll));
    m = mat4_mul(m, mat4_rotation_x(s.rover_pitch));
    m = mat4_mul(m, mat4_rotation_y(s.rover_yaw));
    m = mat4_mul(m, mat4_translation(s.rover_x, s.rover_y, s.rover_z));
    return m;
}

Mat4 make_rover_wheel_to_world(const ApexHorizonState& s,
                               float sx, float sy, float sz,
                               float wheel_spin, float steer,
                               float lx, float ly, float lz) noexcept {
    // Row-vector convention (v * M): apply S, then Rz(pi/2) to tip the Y-cylinder
    // onto the X axle, then Rx(wheel_spin) to roll around its axle, then Ry(steer)
    // around vertical Y, then T(lx, ly, lz) into rover local space.
    Mat4 m = mat4_scale(sx, sy, sz);
    m = mat4_mul(m, mat4_rotation_z(kPi * 0.5f));
    m = mat4_mul(m, mat4_rotation_x(wheel_spin));
    if (steer != 0.0f) {
        m = mat4_mul(m, mat4_rotation_y(steer));
    }
    m = mat4_mul(m, mat4_translation(lx, ly, lz));
    m = mat4_mul(m, mat4_rotation_z(s.rover_roll));
    m = mat4_mul(m, mat4_rotation_x(s.rover_pitch));
    m = mat4_mul(m, mat4_rotation_y(s.rover_yaw));
    m = mat4_mul(m, mat4_translation(s.rover_x, s.rover_y, s.rover_z));
    return m;
}

} // namespace

int ah_tick_world_render(GeaiHostContext* ctx) {
    ApexHorizonState* s = ensure_state(ctx);
    if (!s) return -1;

    // ------------------------------------------------------------------------
    // 1. Lazy Procedural 33x33 Terrain Mesh Upload
    // ------------------------------------------------------------------------
    if (s->terrain_mesh_id == 0u && ctx->create_mesh_3d) {
        s->terrain_mesh_id = build_terrain_mesh(ctx);
    }

    // ------------------------------------------------------------------------
    // 2. Golden-Hour Procedural 3D Skybox, Atmospheric Fog & Post-Processing
    // ------------------------------------------------------------------------
    if (ctx->set_skybox_3d) {
        GeaiSkybox3D sky{};
        sky.enabled = 1u;
        // Deep cobalt zenith fading into warm amber horizon
        sky.zenith_r = 0.08f;
        sky.zenith_g = 0.17f;
        sky.zenith_b = 0.40f;
        sky.horizon_r = 0.96f;
        sky.horizon_g = 0.56f;
        sky.horizon_b = 0.27f;
        sky.ground_r = 0.30f;
        sky.ground_g = 0.19f;
        sky.ground_b = 0.12f;
        // Glowing golden-hour sun direction (low for dramatic shadows)
        sky.sun_dir_x = 0.62f;
        sky.sun_dir_y = 0.34f;
        sky.sun_dir_z = 0.71f;
        sky.sun_r = 1.0f;
        sky.sun_g = 0.86f;
        sky.sun_b = 0.56f;
        sky.sun_intensity = 2.6f;
        ctx->set_skybox_3d(ctx->render_user, &sky);
    }

    if (ctx->set_fog_3d) {
        GeaiFog3D fog{};
        fog.enabled = 1u;
        fog.start = 24.0f;
        fog.end = 86.0f;
        fog.r = 0.92f;
        fog.g = 0.57f;
        fog.b = 0.31f;
        ctx->set_fog_3d(ctx->render_user, &fog);
    }

    if (ctx->set_post_process_v2) {
        GeaiPostProcessV2 pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 0.85f;
        pp.bloom_intensity = 0.42f;
        pp.exposure = 1.12f;
        pp.vignette = 0.22f;
        pp.ssao_strength = 0.45f;
        pp.saturation = 1.12f;
        pp.contrast = 1.08f;
        pp.temperature = 0.14f;
        pp.chromatic_aberration = (s->nitro_active > 0.5f) ? 0.0038f : 0.0012f;
        pp.film_grain = 0.015f;
        ctx->set_post_process_v2(ctx->render_user, &pp);
    } else if (ctx->set_post_process) {
        GeaiPostProcess pp{};
        pp.enable_bloom = 1u;
        pp.bloom_threshold = 0.85f;
        pp.bloom_intensity = 0.42f;
        pp.exposure = 1.12f;
        pp.vignette = 0.22f;
        ctx->set_post_process(ctx->render_user, &pp);
    }

    if (ctx->set_shadow_config_3d) {
        GeaiShadowConfig3D scfg{};
        scfg.enabled = 1u;
        scfg.ortho_half_size = 36.0f;
        scfg.near_z = 1.0f;
        scfg.far_z = 120.0f;
        scfg.bias = 0.0015f;
        scfg.strength = 0.72f;
        ctx->set_shadow_config_3d(ctx->render_user, &scfg);
    }

    // ------------------------------------------------------------------------
    // 3. 3D Perspective Chase Camera & 3D Spatial Audio Listener / Canyon Reverb
    // ------------------------------------------------------------------------
    if (ctx->set_camera_3d) {
        GeaiCamera3D cam{};
        cam.px = s->cam_x;
        cam.py = s->cam_y;
        cam.pz = s->cam_z;
        cam.tx = s->cam_tx;
        cam.ty = s->cam_ty;
        cam.tz = s->cam_tz;
        cam.ux = 0.0f;
        cam.uy = 1.0f;
        cam.uz = 0.0f;
        cam.fov_deg = (s->nitro_active > 0.5f) ? 60.0f : 54.0f;
        cam.near_z = 0.25f;
        cam.far_z = 160.0f;
        ctx->set_camera_3d(ctx->render_user, &cam);
    }

    if (ctx->set_audio_listener_3d) {
        float lx = s->cam_tx - s->cam_x;
        float ly = s->cam_ty - s->cam_y;
        float lz = s->cam_tz - s->cam_z;
        const float llen = std::sqrt(lx * lx + ly * ly + lz * lz);
        if (llen > 1e-5f) {
            const float inv = 1.0f / llen;
            lx *= inv;
            ly *= inv;
            lz *= inv;
        } else {
            lx = 0.0f;
            ly = 0.0f;
            lz = 1.0f;
        }
        GeaiAudioListener3D listener{};
        listener.px = s->cam_x;
        listener.py = s->cam_y;
        listener.pz = s->cam_z;
        listener.vx = s->rover_vx;
        listener.vy = 0.0f;
        listener.vz = s->rover_vz;
        listener.fx = lx;
        listener.fy = ly;
        listener.fz = lz;
        listener.ux = 0.0f;
        listener.uy = 1.0f;
        listener.uz = 0.0f;
        ctx->set_audio_listener_3d(ctx->render_user, &listener);
    }

    if (ctx->set_audio_reverb) {
        ctx->set_audio_reverb(ctx->render_user, 0.42f, 0.55f, 0.18f);
    }

    // ------------------------------------------------------------------------
    // 4. Dynamic 3D Point Lights
    // ------------------------------------------------------------------------
    const float fwd_x = std::sin(s->rover_yaw);
    const float fwd_z = std::cos(s->rover_yaw);

    // Thruster cyan glow
    const float boost_intensity = (s->nitro_active > 0.5f) ? 3.8f : 1.7f;
    emit_light_3d(ctx,
                  s->rover_x - fwd_x * 1.9f, s->rover_y + 0.9f, s->rover_z - fwd_z * 1.9f,
                  10.5f,
                  0.12f, 0.92f, 1.0f,
                  boost_intensity);

    // Forward headlight warm cone glow
    emit_light_3d(ctx,
                  s->rover_x + fwd_x * 2.6f, s->rover_y + 1.1f, s->rover_z + fwd_z * 2.6f,
                  12.0f,
                  1.0f, 0.90f, 0.68f,
                  1.8f);

    // Target active beacon warm gold glow
    const uint32_t tb = s->target_beacon_idx;
    if (tb < kBeaconCount && !s->beacons[tb].collected) {
        emit_light_3d(ctx,
                      s->beacons[tb].x, s->beacons[tb].y + 0.6f, s->beacons[tb].z,
                      11.0f,
                      1.0f, 0.78f, 0.22f,
                      2.2f + 0.4f * std::sin(s->elapsed_sec * 5.0f));
    }

    // ------------------------------------------------------------------------
    // 5. Procedural Terrain Mesh (Vertex-Colored PBR, cast_shadow = 0)
    // ------------------------------------------------------------------------
    if (s->terrain_mesh_id != 0u) {
        emit_pbr(ctx, s->terrain_mesh_id, mat4_identity(),
                 1.0f, 1.0f, 1.0f,
                 0.85f, 0.05f, 0.0f, 0u);
    } else {
        // Fallback plane if host does not implement create_mesh_3d
        emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_PLANE),
                 mat4_srt(80.0f, 1.0f, 80.0f, 0.0f, 0.0f, 0.0f, 0.0f, -0.2f, 0.0f),
                 0.78f, 0.62f, 0.40f,
                 0.88f, 0.04f, 0.0f, 0u);
    }

    // ------------------------------------------------------------------------
    // 5b. Desert Gerstner Water Oasis & Projected 3D Decals (ABI v4.3)
    // ------------------------------------------------------------------------
    if (ctx->emit_water_3d) {
        GeaiWaterPlane3D oasis{};
        oasis.cx = 0.0f;
        oasis.cz = -1.5f;
        oasis.cy = terrain_height(oasis.cx, oasis.cz) + 0.16f;
        oasis.width = 11.5f;
        oasis.depth = 10.5f;
        oasis.wave_amp = 0.08f;
        oasis.wave_freq = 1.65f;
        oasis.shallow_r = 0.14f;
        oasis.shallow_g = 0.76f;
        oasis.shallow_b = 0.78f;
        oasis.deep_r = 0.04f;
        oasis.deep_g = 0.24f;
        oasis.deep_b = 0.44f;
        oasis.alpha = 0.84f;
        ctx->emit_water_3d(ctx->render_user, &oasis);
    }

    if (ctx->emit_decal_3d) {
        const float right_x = std::cos(s->rover_yaw);
        const float right_z = -std::sin(s->rover_yaw);

        // Tire tracks trailing behind the rover's left and right wheels
        for (uint32_t t_idx = 0u; t_idx < 4u; ++t_idx) {
            const float trail_dist = 1.6f + static_cast<float>(t_idx) * 1.45f;
            const float fade = 0.42f * (1.0f - static_cast<float>(t_idx) * 0.20f);
            for (int side = -1; side <= 1; side += 2) {
                const float lateral = static_cast<float>(side) * 0.90f;
                const float dx = s->rover_x - fwd_x * trail_dist + right_x * lateral;
                const float dz = s->rover_z - fwd_z * trail_dist + right_z * lateral;
                GeaiDecal3D track{};
                track.x = dx;
                track.y = terrain_height(dx, dz) + 0.04f;
                track.z = dz;
                track.width = 0.42f;
                track.depth = 1.25f;
                track.rotation_y = s->rover_yaw;
                track.r = 0.22f;
                track.g = 0.15f;
                track.b = 0.10f;
                track.a = fade;
                track.texture_id = 0u;
                ctx->emit_decal_3d(ctx->render_user, &track);
            }
        }

        // Road beacon checkpoint pad markers
        for (uint32_t i = 0u; i < kBeaconCount; ++i) {
            const Beacon3D& b = s->beacons[i];
            if (b.collected) continue;
            const bool is_target = (i == s->target_beacon_idx);
            GeaiDecal3D marker{};
            marker.x = b.x;
            marker.y = terrain_height(b.x, b.z) + 0.05f;
            marker.z = b.z;
            marker.width = is_target ? 2.4f : 1.6f;
            marker.depth = is_target ? 2.4f : 1.6f;
            marker.rotation_y = s->elapsed_sec * 0.8f + b.phase;
            marker.r = is_target ? 1.0f : 0.85f;
            marker.g = is_target ? 0.78f : 0.58f;
            marker.b = 0.18f;
            marker.a = is_target ? 0.55f : 0.30f;
            marker.texture_id = 0u;
            ctx->emit_decal_3d(ctx->render_user, &marker);
        }
    }

    // ------------------------------------------------------------------------
    // 6. 4-Wheel Off-Road Rover (PBR Metallic Chassis + Canopy + 4 Wheels)
    // ------------------------------------------------------------------------
    // Main chassis body
    emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CUBE),
             make_rover_local_to_world(*s, 1.48f, 0.54f, 2.75f, 0.0f, 0.0f, 0.0f, 0.0f, 0.76f, 0.0f),
             0.88f, 0.28f, 0.14f,
             0.25f, 0.78f, 0.0f, 1u);

    // Armored nose hood
    emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CUBE),
             make_rover_local_to_world(*s, 1.24f, 0.30f, 1.10f, 0.14f, 0.0f, 0.0f, 0.0f, 0.94f, 0.72f),
             0.96f, 0.92f, 0.86f,
             0.24f, 0.74f, 0.0f, 1u);

    // Tinted glass cockpit canopy
    emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CUBE),
             make_rover_local_to_world(*s, 1.12f, 0.44f, 1.18f, -0.06f, 0.0f, 0.0f, 0.0f, 1.20f, -0.18f),
             0.12f, 0.18f, 0.26f,
             0.10f, 0.92f, 0.0f, 1u);

    // Rear spoiler bar
    emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CUBE),
             make_rover_local_to_world(*s, 1.56f, 0.10f, 0.34f, 0.08f, 0.0f, 0.0f, 0.0f, 1.38f, -1.28f),
             0.20f, 0.22f, 0.26f,
             0.32f, 0.82f, 0.0f, 1u);

    // Glowing cyan rear thruster
    const float thruster_emissive = (s->nitro_active > 0.5f) ? 2.8f : 1.4f;
    emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CYLINDER),
             make_rover_local_to_world(*s, 0.46f, 0.48f, 0.46f, kPi * 0.5f, 0.0f, 0.0f, 0.0f, 0.72f, -1.48f),
             0.14f, 0.92f, 1.0f,
             0.15f, 0.20f, thruster_emissive, 0u);

    // 4 wheels (rubber tires)
    constexpr float wheel_x[4] = { -0.92f,  0.92f, -0.92f,  0.92f };
    constexpr float wheel_z[4] = {  0.96f,  0.96f, -0.96f, -0.96f };
    for (uint32_t w = 0u; w < 4u; ++w) {
        const float steer = (w < 2u) ? s->steer_angle : 0.0f;
        // Cylinder axis is Y -> Rz(pi/2) aligns axle with X, then Rx(spin), then Ry(steer)
        emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CYLINDER),
                 make_rover_wheel_to_world(*s, 0.84f, 0.42f, 0.84f,
                                           s->wheel_spin, steer,
                                           wheel_x[w], 0.42f, wheel_z[w]),
                 0.13f, 0.13f, 0.14f,
                 0.88f, 0.08f, 0.0f, 1u);
    }

    // 4 bright alloy wheel hubs (emitted consecutively for instancing)
    for (uint32_t w = 0u; w < 4u; ++w) {
        const float steer = (w < 2u) ? s->steer_angle : 0.0f;
        emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CYLINDER),
                 make_rover_wheel_to_world(*s, 0.44f, 0.48f, 0.44f,
                                           s->wheel_spin, steer,
                                           wheel_x[w], 0.42f, wheel_z[w]),
                 0.82f, 0.85f, 0.90f,
                 0.20f, 0.92f, 0.0f, 0u);
    }

    // ------------------------------------------------------------------------
    // 7. GPU-Instanced Canyon Boulders (32 consecutive identical mesh+material)
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kBoulderCount; ++i) {
        const Prop3D& b = s->boulders[i];
        emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CUBE),
                 mat4_srt(b.sx, b.sy, b.sz, 0.08f, b.rot_y, -0.05f, b.x, b.y, b.z),
                 0.62f, 0.36f, 0.25f,
                 0.88f, 0.04f, 0.0f, 1u);
    }

    // ------------------------------------------------------------------------
    // 8. GPU-Instanced Pine/Crystal Spires (24 consecutive identical mesh+material)
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kSpireCount; ++i) {
        const Prop3D& sp = s->spires[i];
        emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CYLINDER),
                 mat4_srt(sp.sx, sp.sy, sp.sz, 0.0f, sp.rot_y, 0.0f, sp.x, sp.y, sp.z),
                 0.22f, 0.46f, 0.30f,
                 0.45f, 0.18f, 0.0f, 1u);
    }

    // ------------------------------------------------------------------------
    // 9. Golden Energy Beacons (Emissive Rotating Crystals, ABI v4.6 PBR v2)
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kBeaconCount; ++i) {
        const Beacon3D& b = s->beacons[i];
        if (b.collected) continue;
        const float bob = std::sin(s->elapsed_sec * 3.2f + b.phase) * 0.28f;
        const float rot = s->elapsed_sec * 2.1f + b.phase;
        const bool is_target = (i == s->target_beacon_idx);
        const Mat4 model = mat4_srt(0.58f, 0.58f, 0.58f, rot * 0.5f, rot, kPi * 0.25f,
                                    b.x, b.y + bob, b.z);
        if (ctx->emit_mesh_3d_pbr_v2) {
            GeaiMesh3DPbrV2Instance inst{};
            inst.mesh_id = static_cast<uint32_t>(GEAI_MESH_CUBE);
            std::memcpy(inst.model_mat4, model.m, sizeof(inst.model_mat4));
            inst.r = 1.0f;
            inst.g = is_target ? 0.88f : 0.78f;
            inst.b = is_target ? 0.28f : 0.20f;
            inst.a = 1.0f;
            inst.roughness = 0.14f;
            inst.metallic = 0.88f;
            inst.emissive = is_target ? (1.85f + 0.35f * std::sin(s->elapsed_sec * 5.0f)) : 1.35f;
            inst.normal_scale = 1.0f;
            inst.albedo_tex_id = 0u;
            inst.normal_tex_id = 0u;
            inst.orm_tex_id = 0u;
            inst.emissive_tex_id = 0u;
            inst.cast_shadow = 0u;
            inst.alpha_mode = 0u;
            inst.alpha_cutoff = 0.5f;
            inst.double_sided = 0u;
            ctx->emit_mesh_3d_pbr_v2(ctx->render_user, &inst);
        } else {
            emit_pbr(ctx, static_cast<uint32_t>(GEAI_MESH_CUBE),
                     model,
                     1.0f, 0.80f, 0.22f,
                     0.16f, 0.85f, 1.4f, 0u);
        }

        if (is_target && ctx->emit_sphere_wire_3d) {
            const float pulse_r = 1.05f + 0.12f * std::sin(s->elapsed_sec * 4.0f);
            ctx->emit_sphere_wire_3d(ctx->render_user,
                                     b.x, b.y + bob, b.z,
                                     pulse_r,
                                     1.0f, 0.86f, 0.30f);
        }
    }

    // ------------------------------------------------------------------------
    // 9b. Semantic Entity Telemetry (ABI v4.6 SoM & Playtest Bot Visibility)
    // ------------------------------------------------------------------------
    if (ctx->report_entity_meta) {
        GeaiEntityMeta rover_meta{};
        rover_meta.entity_id = 1u;
        rover_meta.name = "Apex Rover";
        rover_meta.tag = "player";
        rover_meta.x = s->rover_x;
        rover_meta.y = s->rover_y + 0.8f;
        rover_meta.z = s->rover_z;
        rover_meta.radius = kRoverRadius;
        rover_meta.health = 100.0f;
        rover_meta.flags = (s->nitro_active > 0.5f) ? 1u : 0u;
        ctx->report_entity_meta(ctx->render_user, &rover_meta);

        GeaiEntityMeta oasis_meta{};
        oasis_meta.entity_id = 2u;
        oasis_meta.name = "Desert Oasis";
        oasis_meta.tag = "landmark";
        oasis_meta.x = 0.0f;
        oasis_meta.y = terrain_height(0.0f, -1.5f) + 0.2f;
        oasis_meta.z = -1.5f;
        oasis_meta.radius = 5.5f;
        oasis_meta.health = 100.0f;
        oasis_meta.flags = 0u;
        ctx->report_entity_meta(ctx->render_user, &oasis_meta);

        for (uint32_t i = 0u; i < kBeaconCount; ++i) {
            const Beacon3D& b = s->beacons[i];
            if (b.collected) continue;
            const float bob = std::sin(s->elapsed_sec * 3.2f + b.phase) * 0.28f;
            GeaiEntityMeta bmeta{};
            bmeta.entity_id = 100u + i;
            bmeta.name = (i == s->target_beacon_idx) ? "Target Beacon" : "Canyon Beacon";
            bmeta.tag = "checkpoint";
            bmeta.x = b.x;
            bmeta.y = b.y + bob;
            bmeta.z = b.z;
            bmeta.radius = 0.9f;
            bmeta.health = 100.0f;
            bmeta.flags = (i == s->target_beacon_idx) ? 1u : 0u;
            ctx->report_entity_meta(ctx->render_user, &bmeta);
        }
    }

    // ------------------------------------------------------------------------
    // 10. 3D Billboard Particles (Dust & Cyan/Gold Sparks)
    // ------------------------------------------------------------------------
    for (uint32_t i = 0u; i < kMaxParticles; ++i) {
        const Particle3D& p = s->particles[i];
        if (!p.active) continue;
        const float alpha = (p.max_life > 1e-5f) ? clampf(p.life / p.max_life, 0.0f, 1.0f) : 0.0f;
        const float em = p.additive ? (1.8f * alpha) : 0.0f;
        emit_billboard(ctx,
                       p.x, p.y, p.z,
                       p.size,
                       p.r, p.g, p.b, alpha * (p.additive ? 0.95f : 0.62f),
                       em, p.additive);
    }

    // ------------------------------------------------------------------------
    // 11. HD Top-Left HUD Overlay (Virtual 640x360 Space)
    // ------------------------------------------------------------------------
    emit_hud_rect(ctx, 12.0f, 12.0f, 224.0f, 52.0f, 0.06f, 0.08f, 0.12f, 0.76f);
    emit_hud_rect(ctx, 12.0f, 12.0f, 4.0f, 52.0f, 0.98f, 0.62f, 0.18f, 1.0f);

    emit_hud_text(ctx, 22.0f, 17.0f, 1.25f, 1.0f, 0.84f, 0.42f, 1.0f, "APEX HORIZON 3D");

    const int kmh = static_cast<int>(std::fabs(s->rover_speed) * 4.2f);
    const int alt = static_cast<int>(s->rover_y + 10.0f);
    char line[96];
    std::snprintf(line, sizeof(line), "SPD %3d KM/H  BCN %2u/%u  ALT %2dM",
                  kmh, s->beacons_collected, kBeaconCount, alt);
    emit_hud_text(ctx, 22.0f, 34.0f, 0.85f, 0.90f, 0.94f, 0.98f, 1.0f, line);

    // Nitro bar
    emit_hud_rect(ctx, 22.0f, 50.0f, 198.0f, 6.0f, 0.16f, 0.20f, 0.28f, 0.90f);
    emit_hud_rect(ctx, 22.0f, 50.0f, 198.0f * clampf(s->nitro, 0.0f, 1.0f), 6.0f,
                  (s->nitro_active > 0.5f) ? 0.18f : 0.14f,
                  0.90f,
                  1.0f,
                  0.95f);

    return 0;
}

} // namespace apex_horizon
