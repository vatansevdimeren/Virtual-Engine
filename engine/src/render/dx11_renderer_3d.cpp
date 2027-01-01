#include "dx11_internal.hpp"

// ============================================================================
// dx11_renderer_3d.cpp — 3D Rendering Passes (Shadows, PBR, FX & Debug)
// ============================================================================
// Conventions:
//   - Left-handed (LH) Y-up view & projection matrices (mat4_look_at_lh,
//     mat4_perspective_fov_lh, mat4_ortho_lh) with clockwise (CW) front faces.
//   - Toon outlines use an inverted-hull second pass: front faces are culled
//     (rast_cull_front) and vertex positions are extruded along normals.
//   - Transparent passes (billboards, decals, water, ribbon trails) test depth
//     without writing to the depth buffer (depth_read_only_state).
// ============================================================================

namespace geai::gpu {

void Dx11Renderer::set_directional_light_3d(const DirectionalLight3D& light) {
    if (!impl_) {
        return;
    }
    if (!std::isfinite(light.dir.x) || !std::isfinite(light.dir.y) || !std::isfinite(light.dir.z) ||
        !std::isfinite(light.r) || !std::isfinite(light.g) || !std::isfinite(light.b) ||
        !std::isfinite(light.intensity) || !std::isfinite(light.ambient)) {
        return;
    }
    DirectionalLight3D clean = light;
    clean.r = std::max(clean.r, 0.0f);
    clean.g = std::max(clean.g, 0.0f);
    clean.b = std::max(clean.b, 0.0f);
    clean.intensity = std::max(clean.intensity, 0.0f);
    clean.ambient = std::max(clean.ambient, 0.0f);
    impl_->dir_light_cfg = clean;
}

const DirectionalLight3D& Dx11Renderer::directional_light_3d() const noexcept {
    static const DirectionalLight3D kDefault{};
    return impl_ ? impl_->dir_light_cfg : kDefault;
}

#if GEAI_PLATFORM_WINDOWS

// Implemented in dx11_renderer.cpp (keeps dx11_internal.hpp untouched).
namespace detail::v105 {
inline constexpr u32 kSpotShadowMapSize = 1024u;
void record_proj(const Dx11Renderer::Impl* impl, const Mat4& proj, f32 aspect);
bool begin_spot_shadow(Dx11Renderer::Impl* impl, const SpotLight3D& spot);
void disable_spot_shadow(const Dx11Renderer::Impl* impl);
ID3D11DepthStencilView* get_spot_shadow_dsv(const Dx11Renderer::Impl* impl, Mat4& out_vp);
void bind_3d_extras(Dx11Renderer::Impl* impl);
void unbind_spot_shadow_srv(Dx11Renderer::Impl* impl);
}  // namespace detail::v105

// ============================================================================
// Dx11Renderer::Impl — Shared 3D Rendering Helpers
// ============================================================================

void Dx11Renderer::Impl::draw_3d_lines_internal(const Camera3D& cam,
                                                const DebugVertex3D* verts,
                                                u32 vert_count) {
    if (!initialized || verts == nullptr || vert_count < 2u) {
        return;
    }
    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(DebugVertex3D);
    if (!ensure_dynamic_buffer(device.Get(), debug3d_vb, debug3d_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(debug3d_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, verts, vb_bytes);
    context->Unmap(debug3d_vb.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(vp_width, 1u)) / static_cast<f32>(std::max(vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);

    MeshCB cb{};
    cb.model = Mat4::identity();
    cb.view_proj = Mat4::multiply(view, proj);
    if (FAILED(context->Map(mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    context->Unmap(mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* target_rtv = hdr_rtv.Get();
    context->OMSetRenderTargets(1u, &target_rtv, dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    context->OMSetBlendState(alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    context->OMSetDepthStencilState(depth_enabled_state.Get(), 0u);
    context->RSSetState(rast_no_cull.Get());

    const UINT stride = sizeof(DebugVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {debug3d_vb.Get()};
    ID3D11Buffer* cbs[1] = {mesh_cb.Get()};

    context->IASetInputLayout(debug3d_layout.Get());
    context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    context->VSSetConstantBuffers(0u, 1u, cbs);
    context->VSSetShader(debug3d_vs.Get(), nullptr, 0u);
    context->PSSetShader(debug_ps.Get(), nullptr, 0u);
    context->Draw(static_cast<UINT>(vert_count), 0u);

    frame_finalized = false;
}

u32 Dx11Renderer::Impl::upload_and_bind_spot_lights_ps() {
    if (!spot_lights_cb) {
        return 0u;
    }
    const u32 active_sl = std::min(static_cast<u32>(spot_lights_3d.size()), kMaxSpotLights3D);
    SpotLightsCB scb{};
    scb.spot_count = static_cast<f32>(active_sl);
    for (u32 i = 0u; i < active_sl; ++i) {
        const SpotLight3D& sl = spot_lights_3d[i];
        const Vec3 ndir = vec3_normalize(sl.dir);
        scb.spot_lights[i].pos_x = sl.pos.x;
        scb.spot_lights[i].pos_y = sl.pos.y;
        scb.spot_lights[i].pos_z = sl.pos.z;
        scb.spot_lights[i].range = sl.range;
        scb.spot_lights[i].dir_x = ndir.x;
        scb.spot_lights[i].dir_y = ndir.y;
        scb.spot_lights[i].dir_z = ndir.z;
        scb.spot_lights[i].inner_cos = sl.inner_cos;
        scb.spot_lights[i].r = sl.r;
        scb.spot_lights[i].g = sl.g;
        scb.spot_lights[i].b = sl.b;
        scb.spot_lights[i].outer_cos = sl.outer_cos;
        scb.spot_lights[i].intensity = sl.intensity;
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(context->Map(spot_lights_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        std::memcpy(mapped.pData, &scb, sizeof(scb));
        context->Unmap(spot_lights_cb.Get(), 0u);
    }
    ID3D11Buffer* ps_spot_cb[1] = {spot_lights_cb.Get()};
    context->PSSetConstantBuffers(3u, 1u, ps_spot_cb);
    return active_sl;
}

void Dx11Renderer::Impl::draw_3d_mesh_instanced_internal(const Camera3D& cam,
                                                         const MeshVertex3D* verts,
                                                         u32 vert_count,
                                                         const u32* indices,
                                                         u32 index_count,
                                                         const MeshInstance3D* instances,
                                                         u32 instance_count,
                                                         const Material3D& material,
                                                         Vec3 light_dir,
                                                         const PointLight3D* lights,
                                                         u32 light_count,
                                                         bool depth_write,
                                                         bool clamp_albedo_sampler) {
    if (!initialized || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u ||
        instances == nullptr || instance_count == 0u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    const usize inst_bytes = static_cast<usize>(instance_count) * sizeof(MeshInstance3D);
    if (!ensure_dynamic_buffer(device.Get(), mesh_vb, mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(device.Get(), mesh_ib, mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER) ||
        !ensure_dynamic_buffer(device.Get(), mesh_inst_vb, mesh_inst_vb_cap, inst_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    context->Unmap(mesh_vb.Get(), 0u);

    if (FAILED(context->Map(mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    context->Unmap(mesh_ib.Get(), 0u);

    if (FAILED(context->Map(mesh_inst_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, instances, inst_bytes);
    context->Unmap(mesh_inst_vb.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(vp_width, 1u)) / static_cast<f32>(std::max(vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    detail::v105::record_proj(this, proj, aspect);
    const Vec3 light_dir_norm = dir_light_cfg.enabled ? vec3_normalize(dir_light_cfg.dir) : vec3_normalize(light_dir);
    const u32 active_point_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    MeshCB mesh_cb_data{};
    mesh_cb_data.model = Mat4::identity();
    mesh_cb_data.view_proj = Mat4::multiply(view, proj);
    mesh_cb_data.light_dir_x = light_dir_norm.x;
    mesh_cb_data.light_dir_y = light_dir_norm.y;
    mesh_cb_data.light_dir_z = light_dir_norm.z;
    mesh_cb_data.ambient = dir_light_cfg.enabled ? std::max(dir_light_cfg.ambient, 0.0f) : 0.22f;
    if (dir_light_cfg.enabled) {
        const f32 dir_intensity = std::max(dir_light_cfg.intensity, 0.0f);
        mesh_cb_data.dir_light_r = dir_light_cfg.r * dir_intensity;
        mesh_cb_data.dir_light_g = dir_light_cfg.g * dir_intensity;
        mesh_cb_data.dir_light_b = dir_light_cfg.b * dir_intensity;
    }
    mesh_cb_data.point_light_count = static_cast<f32>(active_point_lights);
    mesh_cb_data.cam_pos_x = cam.pos.x;
    mesh_cb_data.cam_pos_y = cam.pos.y;
    mesh_cb_data.cam_pos_z = cam.pos.z;
    mesh_cb_data.fog_r = fog_3d.r;
    mesh_cb_data.fog_g = fog_3d.g;
    mesh_cb_data.fog_b = fog_3d.b;
    mesh_cb_data.fog_enabled = fog_3d.enabled ? 1.0f : 0.0f;
    mesh_cb_data.fog_start = fog_3d.start;
    mesh_cb_data.fog_end = fog_3d.end;
    mesh_cb_data.pbr_roughness = material.roughness;
    mesh_cb_data.pbr_metallic = material.metallic;
    mesh_cb_data.pbr_emissive = material.emissive;
    mesh_cb_data.pbr_normal_scale = material.normal_scale;
    mesh_cb_data.has_normal_map = is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    mesh_cb_data.has_orm_map = is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    populate_shadow_cb(mesh_cb_data);
    mesh_cb_data.has_emissive_map = is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    record_last_3d_camera(cam, mesh_cb_data.view_proj);
    mesh_cb_data.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    mesh_cb_data.debug_view_mode = static_cast<f32>(static_cast<u32>(debug_view_mode));
    mesh_cb_data.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(material.alpha_mode));
    mesh_cb_data.uv_scale_x = material.uv_scale_x;
    mesh_cb_data.uv_scale_y = material.uv_scale_y;
    mesh_cb_data.uv_offset_x = material.uv_offset_x;
    mesh_cb_data.uv_offset_y = material.uv_offset_y;
    mesh_cb_data.shading_mode = static_cast<f32>(static_cast<u32>(material.shading_mode));
    mesh_cb_data.outline_width = material.outline_width;
    mesh_cb_data.outline_extrude = 0.0f;
    populate_sky_ibl(mesh_cb_data);
    for (u32 i = 0; i < active_point_lights; ++i) {
        mesh_cb_data.point_lights[i].pos_x = lights[i].pos.x;
        mesh_cb_data.point_lights[i].pos_y = lights[i].pos.y;
        mesh_cb_data.point_lights[i].pos_z = lights[i].pos.z;
        mesh_cb_data.point_lights[i].radius = lights[i].radius;
        mesh_cb_data.point_lights[i].r = lights[i].r;
        mesh_cb_data.point_lights[i].g = lights[i].g;
        mesh_cb_data.point_lights[i].b = lights[i].b;
        mesh_cb_data.point_lights[i].intensity = lights[i].intensity;
    }

    if (FAILED(context->Map(mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &mesh_cb_data, sizeof(mesh_cb_data));
    context->Unmap(mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* target_rtv = hdr_rtv.Get();
    context->OMSetRenderTargets(1u, &target_rtv, dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = depth_write && (material.alpha_mode != AlphaMode3D::Blend);
    ID3D11BlendState* blend_state = (material.alpha_mode == AlphaMode3D::Opaque)
                                        ? opaque_blend_state.Get()
                                        : alpha_blend_state.Get();
    context->OMSetBlendState(blend_state, blend_factor, 0xFFFFFFFFu);
    context->OMSetDepthStencilState(
        use_depth_write ? depth_enabled_state.Get() : depth_read_only_state.Get(), 0u);
    context->RSSetState(resolve_3d_rasterizer(material));

    const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
    const UINT offsets[2] = {0u, 0u};
    ID3D11Buffer* vbs[2] = {mesh_vb.Get(), mesh_inst_vb.Get()};
    ID3D11Buffer* cbs[1] = {mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        resolve_texture_srv(material.albedo_tex_id),
        resolve_texture_srv(material.normal_tex_id),
        resolve_texture_srv(material.orm_tex_id),
        shadow_srv.Get(),
        resolve_texture_srv(material.emissive_tex_id),
    };
    ID3D11SamplerState* samps[3] = {
        clamp_albedo_sampler
            ? resolve_texture_sampler(material.albedo_tex_id)
            : resolve_texture_sampler_wrap(material.albedo_tex_id),
        sampler_shadow_pcf.Get(),
        sampler_aniso_wrap.Get(),
    };

    context->IASetInputLayout(mesh_inst_layout.Get());
    context->IASetVertexBuffers(0u, 2u, vbs, strides, offsets);
    context->IASetIndexBuffer(mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetConstantBuffers(0u, 1u, cbs);
    context->PSSetConstantBuffers(0u, 1u, cbs);
    const u32 active_spot_lights = upload_and_bind_spot_lights_ps();
    context->VSSetShader(mesh_inst_vs.Get(), nullptr, 0u);
    context->PSSetShader(mesh_ps.Get(), nullptr, 0u);
    context->PSSetShaderResources(0u, 5u, srvs);
    context->PSSetSamplers(0u, 3u, samps);
    detail::v105::bind_3d_extras(this);
    context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);
    detail::v105::unbind_spot_shadow_srv(this);

    stats.triangles_3d += (index_count / 3u) * instance_count;
    stats.lights_active = std::max(stats.lights_active, active_point_lights + active_spot_lights);
    frame_finalized = false;
}

// ============================================================================
// Procedural 3D Skybox
// ============================================================================

void Dx11Renderer::draw_skybox_3d(const Camera3D& cam) {
    if (!is_initialized() || !impl_->skybox_3d.enabled || !impl_->skybox_ps) {
        return;
    }

    const Vec3 fwd = vec3_normalize(vec3_sub(cam.target, cam.pos));
    const Vec3 right = safe_right_axis(cam.up, fwd);
    const Vec3 up = vec3_cross(fwd, right);
    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 sky_view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 sky_proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    impl_->record_last_3d_camera(cam, Mat4::multiply(sky_view, sky_proj));
    detail::v105::record_proj(impl_.get(), sky_proj, aspect);
    const f32 tan_half = std::tan(cam.fov_deg * (kPi / 360.0f));
    const Vec3 sun = vec3_normalize(impl_->skybox_3d.sun_dir);
    const bool has_env = impl_->is_texture_valid(impl_->skybox_3d.env_tex_id);

    SkyCB scb{};
    scb.cam_fwd_x = fwd.x; scb.cam_fwd_y = fwd.y; scb.cam_fwd_z = fwd.z; scb.tan_half_fov = tan_half;
    scb.cam_right_x = right.x; scb.cam_right_y = right.y; scb.cam_right_z = right.z; scb.aspect = aspect;
    scb.cam_up_x = up.x; scb.cam_up_y = up.y; scb.cam_up_z = up.z; scb.pad0 = has_env ? 1.0f : 0.0f;
    scb.zenith_r = impl_->skybox_3d.zenith_r; scb.zenith_g = impl_->skybox_3d.zenith_g; scb.zenith_b = impl_->skybox_3d.zenith_b;
    scb.horizon_r = impl_->skybox_3d.horizon_r; scb.horizon_g = impl_->skybox_3d.horizon_g; scb.horizon_b = impl_->skybox_3d.horizon_b;
    scb.ground_r = impl_->skybox_3d.ground_r; scb.ground_g = impl_->skybox_3d.ground_g; scb.ground_b = impl_->skybox_3d.ground_b;
    scb.sun_dir_x = sun.x; scb.sun_dir_y = sun.y; scb.sun_dir_z = sun.z; scb.sun_intensity = impl_->skybox_3d.sun_intensity;
    scb.sun_r = impl_->skybox_3d.sun_r; scb.sun_g = impl_->skybox_3d.sun_g; scb.sun_b = impl_->skybox_3d.sun_b;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->sky_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &scb, sizeof(scb));
    impl_->context->Unmap(impl_->sky_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, nullptr);
    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->opaque_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    ID3D11ShaderResourceView* env_srv = impl_->resolve_texture_srv(impl_->skybox_3d.env_tex_id);
    ID3D11SamplerState* env_samp = impl_->sampler_linear_wrap.Get();

    impl_->context->IASetInputLayout(nullptr);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetShader(impl_->fs_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->skybox_ps.Get(), nullptr, 0u);
    ID3D11Buffer* cbs[1] = {impl_->sky_cb.Get()};
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetShaderResources(0u, 1u, &env_srv);
    impl_->context->PSSetSamplers(0u, 1u, &env_samp);
    impl_->context->Draw(3u, 0u);
    impl_->frame_finalized = false;
}

// ============================================================================
// Directional Shadow Map Pass
// ============================================================================

void Dx11Renderer::begin_shadow_pass(const ShadowConfig3D& cfg) {
    if (!is_initialized() || !impl_->shadow_dsv) {
        return;
    }
    impl_->unbind_ps_srvs();
    detail::v105::unbind_spot_shadow_srv(impl_.get());
    impl_->shadow_cfg = cfg;

    bool spot_active = false;
    if (impl_->post_cfg.spot_shadow_enabled && !impl_->spot_lights_3d.empty()) {
        spot_active = detail::v105::begin_spot_shadow(impl_.get(), impl_->spot_lights_3d[0]);
    } else {
        detail::v105::disable_spot_shadow(impl_.get());
    }

    if (!cfg.enabled) {
        impl_->shadow_map_valid = false;
        impl_->active_shadow_cascades = 1u;
        if (spot_active) {
            impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
            impl_->context->RSSetState(impl_->rast_shadow ? impl_->rast_shadow.Get() : impl_->rast_cull_back.Get());
        }
        return;
    }

    const u32 cascade_count = (cfg.cascade_count <= 1u) ? 1u : kShadowCascadeCount;
    const Vec3 ldir = vec3_normalize(cfg.light_dir);
    const f32 base_ortho = std::max(cfg.ortho_half_size, 1.0f);
    const f32 half_sizes[kShadowCascadeCount] = {
        (cascade_count == 1u) ? base_ortho : std::max(base_ortho * 0.28f, 1.0f),
        std::max(base_ortho * 0.72f, 1.0f),
        std::max(base_ortho * 1.80f, 1.0f),
    };

    const Vec3 up = (std::fabs(ldir.y) > 0.98f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 z_axis = vec3_normalize({-ldir.x, -ldir.y, -ldir.z});
    const Vec3 x_axis = safe_right_axis(up, z_axis);
    const Vec3 y_axis = vec3_cross(z_axis, x_axis);

    for (u32 c = 0u; c < kShadowCascadeCount; ++c) {
        const f32 half_size = half_sizes[(c < cascade_count) ? c : (cascade_count - 1u)];
        const f32 dist = std::max(half_size * 1.6f, 20.0f);
        const f32 near_z = std::max(cfg.near_z, 0.1f);
        const f32 far_z = std::max(cfg.far_z, dist + half_size * 2.0f);
        const f32 tile_res = static_cast<f32>((cascade_count == 1u) ? kShadowAtlasWidth : kShadowCascadeSize);
        const f32 world_units_per_texel = (half_size * 2.0f) / tile_res;
        const f32 fx = std::floor(vec3_dot(cfg.focus_pos, x_axis) / world_units_per_texel) * world_units_per_texel;
        const f32 fy = std::floor(vec3_dot(cfg.focus_pos, y_axis) / world_units_per_texel) * world_units_per_texel;
        const f32 fz = vec3_dot(cfg.focus_pos, z_axis);
        const Vec3 snapped_focus{
            x_axis.x * fx + y_axis.x * fy + z_axis.x * fz,
            x_axis.y * fx + y_axis.y * fy + z_axis.y * fz,
            x_axis.z * fx + y_axis.z * fy + z_axis.z * fz,
        };
        const Vec3 light_pos{
            snapped_focus.x + ldir.x * dist,
            snapped_focus.y + ldir.y * dist,
            snapped_focus.z + ldir.z * dist,
        };
        const Mat4 lview = mat4_look_at_lh(light_pos, snapped_focus, up);
        const Mat4 lproj = mat4_ortho_lh(half_size * 2.0f, half_size * 2.0f, near_z, far_z);
        impl_->shadow_vp_cascades[c] = Mat4::multiply(lview, lproj);
        impl_->shadow_cascade_half_sizes[c] = half_size;
    }

    impl_->light_view_proj = impl_->shadow_vp_cascades[0];
    impl_->active_shadow_cascades = cascade_count;
    impl_->shadow_map_valid = true;

    impl_->context->OMSetRenderTargets(0u, nullptr, impl_->shadow_dsv.Get());
    impl_->context->ClearDepthStencilView(impl_->shadow_dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0u);

    D3D11_VIEWPORT svp{};
    svp.Width = static_cast<f32>(kShadowAtlasWidth);
    svp.Height = static_cast<f32>(kShadowAtlasHeight);
    svp.MinDepth = 0.0f;
    svp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &svp);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_shadow ? impl_->rast_shadow.Get() : impl_->rast_cull_back.Get());
}

void Dx11Renderer::draw_shadow_caster(const MeshVertex3D* verts,
                                      u32 vert_count,
                                      const u32* indices,
                                      u32 index_count,
                                      const Mat4* model_matrix) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u) {
        return;
    }
    Mat4 spot_vp = Mat4::identity();
    ID3D11DepthStencilView* spot_dsv = detail::v105::get_spot_shadow_dsv(impl_.get(), spot_vp);
    if (!impl_->shadow_map_valid && !spot_dsv) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->shadow_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    if (spot_dsv) {
        impl_->context->OMSetRenderTargets(0u, nullptr, spot_dsv);
        D3D11_VIEWPORT spot_vp_rect{};
        spot_vp_rect.Width = static_cast<f32>(detail::v105::kSpotShadowMapSize);
        spot_vp_rect.Height = static_cast<f32>(detail::v105::kSpotShadowMapSize);
        spot_vp_rect.MinDepth = 0.0f;
        spot_vp_rect.MaxDepth = 1.0f;
        impl_->context->RSSetViewports(1u, &spot_vp_rect);
        cb.light_view_proj = spot_vp;
        if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
        impl_->context->DrawIndexed(index_count, 0u, 0);
    }
    if (!impl_->shadow_map_valid) {
        return;
    }
    impl_->context->OMSetRenderTargets(0u, nullptr, impl_->shadow_dsv.Get());
    for (u32 cascade_idx = 0u; cascade_idx < impl_->active_shadow_cascades; ++cascade_idx) {
        D3D11_VIEWPORT tile_vp{};
        tile_vp.TopLeftX = static_cast<f32>(cascade_idx * kShadowCascadeSize);
        tile_vp.TopLeftY = 0.0f;
        tile_vp.Width = static_cast<f32>((impl_->active_shadow_cascades == 1u) ? kShadowAtlasWidth : kShadowCascadeSize);
        tile_vp.Height = static_cast<f32>(kShadowCascadeSize);
        tile_vp.MinDepth = 0.0f;
        tile_vp.MaxDepth = 1.0f;
        impl_->context->RSSetViewports(1u, &tile_vp);

        cb.light_view_proj = impl_->shadow_vp_cascades[cascade_idx];
        if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
        impl_->context->DrawIndexed(index_count, 0u, 0);
    }
}

void Dx11Renderer::draw_shadow_caster_instanced(const MeshVertex3D* verts,
                                                u32 vert_count,
                                                const u32* indices,
                                                u32 index_count,
                                                const MeshInstance3D* instances,
                                                u32 instance_count) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u || instances == nullptr || instance_count == 0u) {
        return;
    }
    Mat4 spot_vp = Mat4::identity();
    ID3D11DepthStencilView* spot_dsv = detail::v105::get_spot_shadow_dsv(impl_.get(), spot_vp);
    if (!impl_->shadow_map_valid && !spot_dsv) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    const usize inst_bytes = static_cast<usize>(instance_count) * sizeof(MeshInstance3D);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_inst_vb, impl_->mesh_inst_vb_cap, inst_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_inst_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, instances, inst_bytes);
    impl_->context->Unmap(impl_->mesh_inst_vb.Get(), 0u);

    const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
    const UINT offsets[2] = {0u, 0u};
    ID3D11Buffer* vbs[2] = {impl_->mesh_vb.Get(), impl_->mesh_inst_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_inst_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 2u, vbs, strides, offsets);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->shadow_inst_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);

    MeshCB cb{};
    cb.model = Mat4::identity();
    if (spot_dsv) {
        impl_->context->OMSetRenderTargets(0u, nullptr, spot_dsv);
        D3D11_VIEWPORT spot_vp_rect{};
        spot_vp_rect.Width = static_cast<f32>(detail::v105::kSpotShadowMapSize);
        spot_vp_rect.Height = static_cast<f32>(detail::v105::kSpotShadowMapSize);
        spot_vp_rect.MinDepth = 0.0f;
        spot_vp_rect.MaxDepth = 1.0f;
        impl_->context->RSSetViewports(1u, &spot_vp_rect);
        cb.light_view_proj = spot_vp;
        if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
        impl_->context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);
    }
    if (!impl_->shadow_map_valid) {
        return;
    }
    impl_->context->OMSetRenderTargets(0u, nullptr, impl_->shadow_dsv.Get());
    for (u32 cascade_idx = 0u; cascade_idx < impl_->active_shadow_cascades; ++cascade_idx) {
        D3D11_VIEWPORT tile_vp{};
        tile_vp.TopLeftX = static_cast<f32>(cascade_idx * kShadowCascadeSize);
        tile_vp.TopLeftY = 0.0f;
        tile_vp.Width = static_cast<f32>((impl_->active_shadow_cascades == 1u) ? kShadowAtlasWidth : kShadowCascadeSize);
        tile_vp.Height = static_cast<f32>(kShadowCascadeSize);
        tile_vp.MinDepth = 0.0f;
        tile_vp.MaxDepth = 1.0f;
        impl_->context->RSSetViewports(1u, &tile_vp);

        cb.light_view_proj = impl_->shadow_vp_cascades[cascade_idx];
        if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
        impl_->context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);
    }
}

void Dx11Renderer::draw_shadow_caster_skinned(const SkinnedVertex3D* verts,
                                              u32 vert_count,
                                              const u32* indices,
                                              u32 index_count,
                                              const Mat4* bone_matrices,
                                              u32 bone_count,
                                              const Mat4* model_matrix) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u) {
        return;
    }
    Mat4 spot_vp = Mat4::identity();
    ID3D11DepthStencilView* spot_dsv = detail::v105::get_spot_shadow_dsv(impl_.get(), spot_vp);
    if (!impl_->shadow_map_valid && !spot_dsv) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(SkinnedVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_skinned_vb, impl_->mesh_skinned_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_skinned_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_skinned_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    BonePaletteCB bcb{};
    const u32 active_bones = (bone_matrices != nullptr) ? std::min(bone_count, kMaxBones) : 0u;
    for (u32 i = 0u; i < kMaxBones; ++i) {
        bcb.bones[i] = (i < active_bones) ? bone_matrices[i] : Mat4::identity();
    }
    if (FAILED(impl_->context->Map(impl_->bone_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
    impl_->context->Unmap(impl_->bone_cb.Get(), 0u);

    const UINT stride = sizeof(SkinnedVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_skinned_vb.Get()};
    ID3D11Buffer* vs_cbs[2] = {impl_->mesh_cb.Get(), impl_->bone_cb.Get()};
    impl_->context->IASetInputLayout(impl_->shadow_skinned_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 2u, vs_cbs);
    impl_->context->VSSetShader(impl_->shadow_skinned_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    if (spot_dsv) {
        impl_->context->OMSetRenderTargets(0u, nullptr, spot_dsv);
        D3D11_VIEWPORT spot_vp_rect{};
        spot_vp_rect.Width = static_cast<f32>(detail::v105::kSpotShadowMapSize);
        spot_vp_rect.Height = static_cast<f32>(detail::v105::kSpotShadowMapSize);
        spot_vp_rect.MinDepth = 0.0f;
        spot_vp_rect.MaxDepth = 1.0f;
        impl_->context->RSSetViewports(1u, &spot_vp_rect);
        cb.light_view_proj = spot_vp;
        if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
        impl_->context->DrawIndexed(index_count, 0u, 0);
    }
    if (!impl_->shadow_map_valid) {
        return;
    }
    impl_->context->OMSetRenderTargets(0u, nullptr, impl_->shadow_dsv.Get());
    for (u32 cascade_idx = 0u; cascade_idx < impl_->active_shadow_cascades; ++cascade_idx) {
        D3D11_VIEWPORT tile_vp{};
        tile_vp.TopLeftX = static_cast<f32>(cascade_idx * kShadowCascadeSize);
        tile_vp.TopLeftY = 0.0f;
        tile_vp.Width = static_cast<f32>((impl_->active_shadow_cascades == 1u) ? kShadowAtlasWidth : kShadowCascadeSize);
        tile_vp.Height = static_cast<f32>(kShadowCascadeSize);
        tile_vp.MinDepth = 0.0f;
        tile_vp.MaxDepth = 1.0f;
        impl_->context->RSSetViewports(1u, &tile_vp);

        cb.light_view_proj = impl_->shadow_vp_cascades[cascade_idx];
        if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
        impl_->context->DrawIndexed(index_count, 0u, 0);
    }
}

void Dx11Renderer::end_shadow_pass() {
    if (!is_initialized()) {
        return;
    }
    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    D3D11_VIEWPORT vp{};
    vp.TopLeftX = static_cast<f32>(impl_->vp_x);
    vp.TopLeftY = static_cast<f32>(impl_->vp_y);
    vp.Width = static_cast<f32>(std::max(impl_->vp_width, 1u));
    vp.Height = static_cast<f32>(std::max(impl_->vp_height, 1u));
    vp.MinDepth = 0.0f;
    vp.MaxDepth = 1.0f;
    impl_->context->RSSetViewports(1u, &vp);
}

// ============================================================================
// 3D PBR Mesh Pipelines (Static, Instanced & Skinned)
// ============================================================================

void Dx11Renderer::draw_3d_mesh(const Camera3D& cam,
                                const MeshVertex3D* verts,
                                u32 vert_count,
                                const u32* indices,
                                u32 index_count,
                                Vec3 light_dir,
                                const PointLight3D* lights,
                                u32 light_count,
                                const Mat4* model_matrix,
                                u32 texture_id) {
    Material3D mat{};
    mat.albedo_tex_id = texture_id;
    draw_3d_mesh_pbr(cam, verts, vert_count, indices, index_count, mat, light_dir, lights, light_count, model_matrix);
}

void Dx11Renderer::draw_3d_mesh_pbr(const Camera3D& cam,
                                    const MeshVertex3D* verts,
                                    u32 vert_count,
                                    const u32* indices,
                                    u32 index_count,
                                    const Material3D& material,
                                    Vec3 light_dir,
                                    const PointLight3D* lights,
                                    u32 light_count,
                                    const Mat4* model_matrix) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Mat4 view_proj = Mat4::multiply(view, proj);
    impl_->record_last_3d_camera(cam, view_proj);
    detail::v105::record_proj(impl_.get(), proj, aspect);
    const Vec3 light_dir_norm = impl_->dir_light_cfg.enabled
                                    ? vec3_normalize(impl_->dir_light_cfg.dir)
                                    : vec3_normalize(light_dir);
    const u32 active_point_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    MeshCB mesh_cb_data{};
    mesh_cb_data.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    mesh_cb_data.view_proj = view_proj;
    mesh_cb_data.light_dir_x = light_dir_norm.x;
    mesh_cb_data.light_dir_y = light_dir_norm.y;
    mesh_cb_data.light_dir_z = light_dir_norm.z;
    mesh_cb_data.ambient = impl_->dir_light_cfg.enabled ? std::max(impl_->dir_light_cfg.ambient, 0.0f) : 0.22f;
    if (impl_->dir_light_cfg.enabled) {
        const f32 dir_intensity = std::max(impl_->dir_light_cfg.intensity, 0.0f);
        mesh_cb_data.dir_light_r = impl_->dir_light_cfg.r * dir_intensity;
        mesh_cb_data.dir_light_g = impl_->dir_light_cfg.g * dir_intensity;
        mesh_cb_data.dir_light_b = impl_->dir_light_cfg.b * dir_intensity;
    }
    mesh_cb_data.point_light_count = static_cast<f32>(active_point_lights);
    mesh_cb_data.cam_pos_x = cam.pos.x;
    mesh_cb_data.cam_pos_y = cam.pos.y;
    mesh_cb_data.cam_pos_z = cam.pos.z;
    mesh_cb_data.fog_r = impl_->fog_3d.r;
    mesh_cb_data.fog_g = impl_->fog_3d.g;
    mesh_cb_data.fog_b = impl_->fog_3d.b;
    mesh_cb_data.fog_enabled = impl_->fog_3d.enabled ? 1.0f : 0.0f;
    mesh_cb_data.fog_start = impl_->fog_3d.start;
    mesh_cb_data.fog_end = impl_->fog_3d.end;
    mesh_cb_data.pbr_roughness = material.roughness;
    mesh_cb_data.pbr_metallic = material.metallic;
    mesh_cb_data.pbr_emissive = material.emissive;
    mesh_cb_data.pbr_normal_scale = material.normal_scale;
    mesh_cb_data.has_normal_map = impl_->is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    mesh_cb_data.has_orm_map = impl_->is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    impl_->populate_shadow_cb(mesh_cb_data);
    mesh_cb_data.has_emissive_map = impl_->is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    mesh_cb_data.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    mesh_cb_data.debug_view_mode = static_cast<f32>(static_cast<u32>(impl_->debug_view_mode));
    mesh_cb_data.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(material.alpha_mode));
    mesh_cb_data.uv_scale_x = material.uv_scale_x;
    mesh_cb_data.uv_scale_y = material.uv_scale_y;
    mesh_cb_data.uv_offset_x = material.uv_offset_x;
    mesh_cb_data.uv_offset_y = material.uv_offset_y;
    mesh_cb_data.shading_mode = static_cast<f32>(static_cast<u32>(material.shading_mode));
    mesh_cb_data.outline_width = material.outline_width;
    mesh_cb_data.outline_extrude = 0.0f;
    impl_->populate_sky_ibl(mesh_cb_data);
    for (u32 i = 0; i < active_point_lights; ++i) {
        mesh_cb_data.point_lights[i].pos_x = lights[i].pos.x;
        mesh_cb_data.point_lights[i].pos_y = lights[i].pos.y;
        mesh_cb_data.point_lights[i].pos_z = lights[i].pos.z;
        mesh_cb_data.point_lights[i].radius = lights[i].radius;
        mesh_cb_data.point_lights[i].r = lights[i].r;
        mesh_cb_data.point_lights[i].g = lights[i].g;
        mesh_cb_data.point_lights[i].b = lights[i].b;
        mesh_cb_data.point_lights[i].intensity = lights[i].intensity;
    }

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = (material.alpha_mode != AlphaMode3D::Blend);
    ID3D11BlendState* blend_state = (material.alpha_mode == AlphaMode3D::Opaque)
                                        ? impl_->opaque_blend_state.Get()
                                        : impl_->alpha_blend_state.Get();
    impl_->context->OMSetBlendState(blend_state, blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(
        use_depth_write ? impl_->depth_enabled_state.Get() : impl_->depth_read_only_state.Get(), 0u);

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        impl_->resolve_texture_srv(material.albedo_tex_id),
        impl_->resolve_texture_srv(material.normal_tex_id),
        impl_->resolve_texture_srv(material.orm_tex_id),
        impl_->shadow_srv.Get(),
        impl_->resolve_texture_srv(material.emissive_tex_id),
    };
    ID3D11SamplerState* samps[3] = {
        impl_->resolve_texture_sampler_wrap(material.albedo_tex_id),
        impl_->sampler_shadow_pcf.Get(),
        impl_->sampler_aniso_wrap.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    const u32 active_spot_lights = impl_->upload_and_bind_spot_lights_ps();
    impl_->context->VSSetShader(impl_->mesh_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 5u, srvs);
    impl_->context->PSSetSamplers(0u, 3u, samps);
    detail::v105::bind_3d_extras(impl_.get());

    // Inverted-hull toon outline pass: cull front faces (rast_cull_front) so only
    // the normal-extruded back-facing shell is drawn behind the silhouette.
    if (material.shading_mode == ShadingMode3D::Toon &&
        material.outline_width > 0.0005f &&
        impl_->rast_cull_front &&
        !impl_->wireframe_3d &&
        impl_->debug_view_mode == DebugViewMode::Lit) {
        mesh_cb_data.outline_extrude = std::clamp(material.outline_width, 0.001f, 0.08f);
        if (SUCCEEDED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &mesh_cb_data, sizeof(mesh_cb_data));
            impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
            impl_->context->RSSetState(impl_->rast_cull_front.Get());
            impl_->context->DrawIndexed(index_count, 0u, 0);
            impl_->stats.triangles_3d += index_count / 3u;
        }
        mesh_cb_data.outline_extrude = 0.0f;
    }

    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        detail::v105::unbind_spot_shadow_srv(impl_.get());
        return;
    }
    std::memcpy(mapped.pData, &mesh_cb_data, sizeof(mesh_cb_data));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    impl_->context->RSSetState(impl_->resolve_3d_rasterizer(material));
    impl_->context->DrawIndexed(index_count, 0u, 0);
    detail::v105::unbind_spot_shadow_srv(impl_.get());

    impl_->stats.triangles_3d += index_count / 3u;
    impl_->stats.lights_active = std::max(impl_->stats.lights_active, active_point_lights + active_spot_lights);
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_mesh_instanced(const Camera3D& cam,
                                          const MeshVertex3D* verts,
                                          u32 vert_count,
                                          const u32* indices,
                                          u32 index_count,
                                          const MeshInstance3D* instances,
                                          u32 instance_count,
                                          const Material3D& material,
                                          Vec3 light_dir,
                                          const PointLight3D* lights,
                                          u32 light_count) {
    if (!is_initialized()) {
        return;
    }
    impl_->draw_3d_mesh_instanced_internal(cam,
                                           verts,
                                           vert_count,
                                           indices,
                                           index_count,
                                           instances,
                                           instance_count,
                                           material,
                                           light_dir,
                                           lights,
                                           light_count,
                                           true);
}

void Dx11Renderer::draw_3d_mesh_skinned(const Camera3D& cam,
                                        const SkinnedVertex3D* verts,
                                        u32 vert_count,
                                        const u32* indices,
                                        u32 index_count,
                                        const Mat4* bone_matrices,
                                        u32 bone_count,
                                        const Material3D& material,
                                        Vec3 light_dir,
                                        const PointLight3D* lights,
                                        u32 light_count,
                                        const Mat4* model_matrix) {
    if (!is_initialized() || verts == nullptr || vert_count == 0u || indices == nullptr || index_count < 3u) {
        return;
    }

    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(SkinnedVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_skinned_vb, impl_->mesh_skinned_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_skinned_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    impl_->context->Unmap(impl_->mesh_skinned_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    BonePaletteCB bone_cb_data{};
    const u32 active_bones = (bone_matrices != nullptr) ? std::min(bone_count, kMaxBones) : 0u;
    for (u32 i = 0u; i < kMaxBones; ++i) {
        bone_cb_data.bones[i] = (i < active_bones) ? bone_matrices[i] : Mat4::identity();
    }
    if (FAILED(impl_->context->Map(impl_->bone_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bone_cb_data, sizeof(bone_cb_data));
    impl_->context->Unmap(impl_->bone_cb.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Mat4 view_proj = Mat4::multiply(view, proj);
    impl_->record_last_3d_camera(cam, view_proj);
    detail::v105::record_proj(impl_.get(), proj, aspect);
    const Vec3 light_dir_norm = impl_->dir_light_cfg.enabled
                                    ? vec3_normalize(impl_->dir_light_cfg.dir)
                                    : vec3_normalize(light_dir);
    const u32 active_point_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    MeshCB mesh_cb_data{};
    mesh_cb_data.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    mesh_cb_data.view_proj = view_proj;
    mesh_cb_data.light_dir_x = light_dir_norm.x; mesh_cb_data.light_dir_y = light_dir_norm.y; mesh_cb_data.light_dir_z = light_dir_norm.z;
    mesh_cb_data.ambient = impl_->dir_light_cfg.enabled ? std::max(impl_->dir_light_cfg.ambient, 0.0f) : 0.22f;
    if (impl_->dir_light_cfg.enabled) {
        const f32 dir_intensity = std::max(impl_->dir_light_cfg.intensity, 0.0f);
        mesh_cb_data.dir_light_r = impl_->dir_light_cfg.r * dir_intensity;
        mesh_cb_data.dir_light_g = impl_->dir_light_cfg.g * dir_intensity;
        mesh_cb_data.dir_light_b = impl_->dir_light_cfg.b * dir_intensity;
    }
    mesh_cb_data.point_light_count = static_cast<f32>(active_point_lights);
    mesh_cb_data.cam_pos_x = cam.pos.x; mesh_cb_data.cam_pos_y = cam.pos.y; mesh_cb_data.cam_pos_z = cam.pos.z;
    mesh_cb_data.fog_r = impl_->fog_3d.r; mesh_cb_data.fog_g = impl_->fog_3d.g; mesh_cb_data.fog_b = impl_->fog_3d.b;
    mesh_cb_data.fog_enabled = impl_->fog_3d.enabled ? 1.0f : 0.0f;
    mesh_cb_data.fog_start = impl_->fog_3d.start; mesh_cb_data.fog_end = impl_->fog_3d.end;
    mesh_cb_data.pbr_roughness = material.roughness;
    mesh_cb_data.pbr_metallic = material.metallic;
    mesh_cb_data.pbr_emissive = material.emissive;
    mesh_cb_data.pbr_normal_scale = material.normal_scale;
    mesh_cb_data.has_normal_map = impl_->is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    mesh_cb_data.has_orm_map = impl_->is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    impl_->populate_shadow_cb(mesh_cb_data);
    mesh_cb_data.has_emissive_map = impl_->is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    mesh_cb_data.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    mesh_cb_data.debug_view_mode = static_cast<f32>(static_cast<u32>(impl_->debug_view_mode));
    mesh_cb_data.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(material.alpha_mode));
    mesh_cb_data.uv_scale_x = material.uv_scale_x;
    mesh_cb_data.uv_scale_y = material.uv_scale_y;
    mesh_cb_data.uv_offset_x = material.uv_offset_x;
    mesh_cb_data.uv_offset_y = material.uv_offset_y;
    mesh_cb_data.shading_mode = static_cast<f32>(static_cast<u32>(material.shading_mode));
    mesh_cb_data.outline_width = material.outline_width;
    mesh_cb_data.outline_extrude = 0.0f;
    impl_->populate_sky_ibl(mesh_cb_data);
    for (u32 i = 0; i < active_point_lights; ++i) {
        mesh_cb_data.point_lights[i].pos_x = lights[i].pos.x; mesh_cb_data.point_lights[i].pos_y = lights[i].pos.y; mesh_cb_data.point_lights[i].pos_z = lights[i].pos.z;
        mesh_cb_data.point_lights[i].radius = lights[i].radius;
        mesh_cb_data.point_lights[i].r = lights[i].r; mesh_cb_data.point_lights[i].g = lights[i].g; mesh_cb_data.point_lights[i].b = lights[i].b;
        mesh_cb_data.point_lights[i].intensity = lights[i].intensity;
    }

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = (material.alpha_mode != AlphaMode3D::Blend);
    ID3D11BlendState* blend_state = (material.alpha_mode == AlphaMode3D::Opaque)
                                        ? impl_->opaque_blend_state.Get()
                                        : impl_->alpha_blend_state.Get();
    impl_->context->OMSetBlendState(blend_state, blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(
        use_depth_write ? impl_->depth_enabled_state.Get() : impl_->depth_read_only_state.Get(), 0u);

    const UINT stride = sizeof(SkinnedVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_skinned_vb.Get()};
    ID3D11Buffer* vs_cbs[2] = {impl_->mesh_cb.Get(), impl_->bone_cb.Get()};
    ID3D11Buffer* ps_cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        impl_->resolve_texture_srv(material.albedo_tex_id),
        impl_->resolve_texture_srv(material.normal_tex_id),
        impl_->resolve_texture_srv(material.orm_tex_id),
        impl_->shadow_srv.Get(),
        impl_->resolve_texture_srv(material.emissive_tex_id),
    };
    ID3D11SamplerState* samps[3] = {
        impl_->resolve_texture_sampler_wrap(material.albedo_tex_id),
        impl_->sampler_shadow_pcf.Get(),
        impl_->sampler_aniso_wrap.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_skinned_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 2u, vs_cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, ps_cbs);
    const u32 active_spot_lights = impl_->upload_and_bind_spot_lights_ps();
    impl_->context->VSSetShader(impl_->mesh_skinned_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 5u, srvs);
    impl_->context->PSSetSamplers(0u, 3u, samps);
    detail::v105::bind_3d_extras(impl_.get());

    // Inverted-hull toon outline pass: cull front faces (rast_cull_front) so only
    // the normal-extruded back-facing shell is drawn behind the silhouette.
    if (material.shading_mode == ShadingMode3D::Toon &&
        material.outline_width > 0.0005f &&
        impl_->rast_cull_front &&
        !impl_->wireframe_3d &&
        impl_->debug_view_mode == DebugViewMode::Lit) {
        mesh_cb_data.outline_extrude = std::clamp(material.outline_width, 0.001f, 0.08f);
        if (SUCCEEDED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &mesh_cb_data, sizeof(mesh_cb_data));
            impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);
            impl_->context->RSSetState(impl_->rast_cull_front.Get());
            impl_->context->DrawIndexed(index_count, 0u, 0);
            impl_->stats.triangles_3d += index_count / 3u;
        }
        mesh_cb_data.outline_extrude = 0.0f;
    }

    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        detail::v105::unbind_spot_shadow_srv(impl_.get());
        return;
    }
    std::memcpy(mapped.pData, &mesh_cb_data, sizeof(mesh_cb_data));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    impl_->context->RSSetState(impl_->resolve_3d_rasterizer(material));
    impl_->context->DrawIndexed(index_count, 0u, 0);
    detail::v105::unbind_spot_shadow_srv(impl_.get());

    impl_->stats.triangles_3d += index_count / 3u;
    impl_->stats.lights_active = std::max(impl_->stats.lights_active, active_point_lights + active_spot_lights);
    impl_->frame_finalized = false;
}

// ============================================================================
// 3D Billboards, Decals & Gerstner Water
// ============================================================================

void Dx11Renderer::draw_3d_billboards(const Camera3D& cam,
                                      const Billboard3D* billboards,
                                      u32 count) {
    if (!is_initialized() || billboards == nullptr || count == 0u) {
        return;
    }

    // Depth-read-only transparent sorting: partition alpha-blended billboards
    // first and sort them back-to-front from the camera; additive billboards
    // are order-independent and follow afterward.
    std::vector<u32> order(count);
    for (u32 i = 0u; i < count; ++i) {
        order[i] = i;
    }
    auto dist_sq_from_cam = [&](u32 idx) -> f32 {
        const Vec3 delta = vec3_sub(billboards[idx].pos, cam.pos);
        return vec3_dot(delta, delta);
    };
    const auto alpha_end = std::stable_partition(order.begin(), order.end(), [&](u32 idx) {
        return billboards[idx].blend == BlendMode::Alpha;
    });
    std::stable_sort(order.begin(), alpha_end, [&](u32 a, u32 b) {
        return dist_sq_from_cam(a) > dist_sq_from_cam(b);
    });

    std::vector<GpuBillboard3D> gpu_billboards(count);
    for (u32 i = 0u; i < count; ++i) {
        const Billboard3D& billboard = billboards[order[i]];
        const bool default_uv = (billboard.u1 <= billboard.u0 && billboard.v1 <= billboard.v0);
        gpu_billboards[i] = GpuBillboard3D{
            billboard.pos.x, billboard.pos.y, billboard.pos.z, billboard.size,
            billboard.r, billboard.g, billboard.b, billboard.a,
            billboard.emissive, billboard.rotation, std::max(billboard.soft_fade, 0.0f),
            default_uv ? 0.0f : billboard.u0,
            default_uv ? 0.0f : billboard.v0,
            default_uv ? 1.0f : billboard.u1,
            default_uv ? 1.0f : billboard.v1,
        };
    }

    const usize vb_bytes = gpu_billboards.size() * sizeof(GpuBillboard3D);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->bb_vb, impl_->bb_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->bb_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, gpu_billboards.data(), vb_bytes);
    impl_->context->Unmap(impl_->bb_vb.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    impl_->last_cam_near_z = std::max(cam.near_z, 0.001f);
    impl_->last_cam_far_z = std::max(cam.far_z, impl_->last_cam_near_z + 0.1f);
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 fwd = vec3_normalize(vec3_sub(cam.target, cam.pos));
    const Vec3 right = safe_right_axis(cam.up, fwd);
    const Vec3 up = vec3_cross(fwd, right);

    BillboardCB billboard_cb{};
    billboard_cb.view_proj = Mat4::multiply(view, proj);
    billboard_cb.cam_right_x = right.x; billboard_cb.cam_right_y = right.y; billboard_cb.cam_right_z = right.z;
    billboard_cb.cam_up_x = up.x; billboard_cb.cam_up_y = up.y; billboard_cb.cam_up_z = up.z;
    billboard_cb.has_texture = impl_->is_texture_valid(billboards[order[0]].texture_id) ? 1.0f : 0.0f;
    if (FAILED(impl_->context->Map(impl_->bb_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &billboard_cb, sizeof(billboard_cb));
    impl_->context->Unmap(impl_->bb_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());
    impl_->context->OMSetDepthStencilState(impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(GpuBillboard3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->bb_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->bb_cb.Get()};
    impl_->context->IASetInputLayout(impl_->bb_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->bb_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->bb_ps.Get(), nullptr, 0u);

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 run_start = 0u;
    while (run_start < count) {
        const u32 tex_id = billboards[order[run_start]].texture_id;
        const BlendMode mode = billboards[order[run_start]].blend;
        u32 run_end = run_start + 1u;
        while (run_end < count &&
               billboards[order[run_end]].texture_id == tex_id &&
               billboards[order[run_end]].blend == mode) {
            ++run_end;
        }
        const f32 run_has_tex = impl_->is_texture_valid(tex_id) ? 1.0f : 0.0f;
        if (run_has_tex != billboard_cb.has_texture) {
            billboard_cb.has_texture = run_has_tex;
            if (SUCCEEDED(impl_->context->Map(impl_->bb_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, &billboard_cb, sizeof(billboard_cb));
                impl_->context->Unmap(impl_->bb_cb.Get(), 0u);
            }
        }
        ID3D11BlendState* blend_state = (mode == BlendMode::Additive)
                                            ? impl_->additive_blend_state.Get()
                                            : impl_->alpha_blend_state.Get();
        impl_->context->OMSetBlendState(blend_state, blend_factor, 0xFFFFFFFFu);
        impl_->bind_quad_texture(tex_id);
        impl_->context->DrawInstanced(4u, run_end - run_start, 0u, run_start);
        run_start = run_end;
    }
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
    impl_->stats.quads_drawn += count;
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_decals(const Camera3D& cam,
                                  const Decal3D* decals,
                                  u32 count,
                                  const Vec3& light_dir,
                                  const PointLight3D* point_lights,
                                  u32 point_light_count) {
    if (!is_initialized() || decals == nullptr || count == 0u) {
        return;
    }
    // Oriented surface decals rendered with depth_write = false (depth read-only)
    // and a slight normal offset (0.025 units) to avoid z-fighting.
    std::vector<MeshVertex3D> quad_verts;
    std::vector<u32> quad_indices;
    build_plane_mesh(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, quad_verts, quad_indices);

    std::vector<MeshInstance3D> instances(count);
    for (u32 i = 0u; i < count; ++i) {
        const Decal3D& decal = decals[i];
        Vec3 normal = decal.normal;
        if (!std::isfinite(normal.x) || !std::isfinite(normal.y) || !std::isfinite(normal.z) ||
            vec3_dot(normal, normal) <= 1e-10f) {
            normal = {0.0f, 1.0f, 0.0f};
        } else {
            normal = vec3_normalize(normal);
        }
        const Vec3 ref_up = (std::fabs(normal.y) > 0.99f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
        const Vec3 right0 = vec3_normalize(vec3_cross(normal, ref_up));
        const Vec3 fwd0 = vec3_cross(right0, normal);
        const f32 cos_angle = std::cos(decal.rotation_y);
        const f32 sin_angle = std::sin(decal.rotation_y);
        const f32 scale_x = std::max(decal.width, 0.05f);
        const f32 scale_z = std::max(decal.depth, 0.05f);
        const Vec3 tangent{
            (right0.x * cos_angle + fwd0.x * sin_angle) * scale_x,
            (right0.y * cos_angle + fwd0.y * sin_angle) * scale_x,
            (right0.z * cos_angle + fwd0.z * sin_angle) * scale_x,
        };
        const Vec3 bitangent{
            (fwd0.x * cos_angle - right0.x * sin_angle) * scale_z,
            (fwd0.y * cos_angle - right0.y * sin_angle) * scale_z,
            (fwd0.z * cos_angle - right0.z * sin_angle) * scale_z,
        };
        Mat4 model{};
        model.m[0] = tangent.x;   model.m[1] = tangent.y;   model.m[2] = tangent.z;   model.m[3] = 0.0f;
        model.m[4] = normal.x;    model.m[5] = normal.y;    model.m[6] = normal.z;    model.m[7] = 0.0f;
        model.m[8] = bitangent.x; model.m[9] = bitangent.y; model.m[10] = bitangent.z; model.m[11] = 0.0f;
        model.m[12] = decal.pos.x + normal.x * 0.025f;
        model.m[13] = decal.pos.y + normal.y * 0.025f;
        model.m[14] = decal.pos.z + normal.z * 0.025f;
        model.m[15] = 1.0f;
        instances[i].model = model;
        instances[i].r = decal.r;
        instances[i].g = decal.g;
        instances[i].b = decal.b;
        instances[i].a = decal.a;
    }
    u32 run_start = 0u;
    while (run_start < count) {
        const u32 tex_id = decals[run_start].texture_id;
        u32 run_end = run_start + 1u;
        while (run_end < count && decals[run_end].texture_id == tex_id) {
            ++run_end;
        }
        Material3D mat{};
        mat.roughness = 0.85f;
        mat.metallic = 0.0f;
        mat.albedo_tex_id = tex_id;
        mat.alpha_mode = AlphaMode3D::Blend;
        impl_->draw_3d_mesh_instanced_internal(cam,
                                               quad_verts.data(),
                                               static_cast<u32>(quad_verts.size()),
                                               quad_indices.data(),
                                               static_cast<u32>(quad_indices.size()),
                                               instances.data() + run_start,
                                               run_end - run_start,
                                               mat,
                                               light_dir,
                                               point_lights,
                                               point_light_count,
                                               false,
                                               true);
        run_start = run_end;
    }
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
}

void Dx11Renderer::draw_3d_water(const Camera3D& cam,
                                 const WaterPlane3D& water,
                                 Vec3 light_dir) {
    if (!is_initialized() || !impl_->water_vs || !impl_->water_ps) {
        return;
    }
    constexpr u32 kGrid = 24u;
    std::vector<MeshVertex3D> verts;
    std::vector<u32> indices;
    verts.reserve((kGrid + 1u) * (kGrid + 1u));
    indices.reserve(kGrid * kGrid * 6u);
    const f32 half_w = std::max(water.width, 1.0f) * 0.5f;
    const f32 half_d = std::max(water.depth, 1.0f) * 0.5f;
    for (u32 z = 0u; z <= kGrid; ++z) {
        const f32 tz = static_cast<f32>(z) / static_cast<f32>(kGrid);
        for (u32 x = 0u; x <= kGrid; ++x) {
            const f32 tx = static_cast<f32>(x) / static_cast<f32>(kGrid);
            MeshVertex3D v{};
            v.px = water.center.x + (tx * 2.0f - 1.0f) * half_w;
            v.py = water.center.y;
            v.pz = water.center.z + (tz * 2.0f - 1.0f) * half_d;
            v.ny = 1.0f;
            v.u = tx;
            v.v = tz;
            verts.push_back(v);
        }
    }
    for (u32 z = 0u; z < kGrid; ++z) {
        for (u32 x = 0u; x < kGrid; ++x) {
            const u32 i0 = z * (kGrid + 1u) + x;
            const u32 i1 = i0 + 1u;
            const u32 i2 = i0 + (kGrid + 1u);
            const u32 i3 = i2 + 1u;
            indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
            indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
        }
    }

    const usize vb_bytes = verts.size() * sizeof(MeshVertex3D);
    const usize ib_bytes = indices.size() * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts.data(), vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices.data(), ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    impl_->last_cam_near_z = std::max(cam.near_z, 0.001f);
    impl_->last_cam_far_z = std::max(cam.far_z, impl_->last_cam_near_z + 0.1f);
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    detail::v105::record_proj(impl_.get(), proj, aspect);
    const Vec3 norm_light = impl_->dir_light_cfg.enabled
                                ? vec3_normalize(impl_->dir_light_cfg.dir)
                                : vec3_normalize(light_dir);

    WaterCB wcb{};
    wcb.view_proj = Mat4::multiply(view, proj);
    wcb.cam_pos_x = cam.pos.x; wcb.cam_pos_y = cam.pos.y; wcb.cam_pos_z = cam.pos.z;
    wcb.time_sec = water.time_sec;
    wcb.wave_amp = water.wave_amp; wcb.wave_freq = water.wave_freq; wcb.alpha = water.alpha;
    wcb.shallow_r = water.shallow_r; wcb.shallow_g = water.shallow_g; wcb.shallow_b = water.shallow_b;
    wcb.deep_r = water.deep_r; wcb.deep_g = water.deep_g; wcb.deep_b = water.deep_b;
    wcb.sun_dir_x = norm_light.x; wcb.sun_dir_y = norm_light.y; wcb.sun_dir_z = norm_light.z;
    if (FAILED(impl_->context->Map(impl_->water_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &wcb, sizeof(wcb));
    impl_->context->Unmap(impl_->water_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());
    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->water_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->water_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->water_ps.Get(), nullptr, 0u);
    impl_->context->DrawIndexed(static_cast<UINT>(indices.size()), 0u, 0);

    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
    impl_->stats.triangles_3d += static_cast<u32>(indices.size() / 3u);
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_3d_trail(const Camera3D& cam,
                                 const TrailPoint3D* points,
                                 u32 point_count,
                                 u32 texture_id,
                                 BlendMode blend) {
    if (!is_initialized() || points == nullptr || point_count < 2u) {
        return;
    }

    std::vector<MeshVertex3D> verts;
    std::vector<u32> indices;
    verts.reserve(static_cast<usize>(point_count) * 2u);
    indices.reserve(static_cast<usize>(point_count - 1u) * 6u);

    // Camera-facing ribbon trail rendered depth-read-only so trails intersect
    // cleanly with opaque geometry without occluding other transparent FX.
    const f32 segment_count_f = static_cast<f32>(point_count - 1u);
    for (u32 i = 0u; i < point_count; ++i) {
        const TrailPoint3D& point = points[i];
        Vec3 dir{};
        if (i == 0u) {
            dir = vec3_sub(points[1].pos, points[0].pos);
        } else if (i + 1u == point_count) {
            dir = vec3_sub(points[i].pos, points[i - 1u].pos);
        } else {
            dir = vec3_sub(points[i + 1u].pos, points[i - 1u].pos);
        }
        const Vec3 to_cam = vec3_normalize(vec3_sub(cam.pos, point.pos));
        Vec3 side = vec3_cross(dir, to_cam);
        if (vec3_dot(side, side) <= 1e-10f) {
            side = safe_right_axis(cam.up, to_cam);
        } else {
            side = vec3_normalize(side);
        }
        const f32 half_width = std::max(point.width, 0.001f) * 0.5f;
        const f32 u = static_cast<f32>(i) / segment_count_f;

        verts.push_back(MeshVertex3D{
            point.pos.x + side.x * half_width, point.pos.y + side.y * half_width, point.pos.z + side.z * half_width,
            to_cam.x, to_cam.y, to_cam.z,
            point.r, point.g, point.b, point.a,
            u, 0.0f,
        });
        verts.push_back(MeshVertex3D{
            point.pos.x - side.x * half_width, point.pos.y - side.y * half_width, point.pos.z - side.z * half_width,
            to_cam.x, to_cam.y, to_cam.z,
            point.r, point.g, point.b, point.a,
            u, 1.0f,
        });
    }
    for (u32 i = 0u; i + 1u < point_count; ++i) {
        const u32 i0 = i * 2u;
        const u32 i1 = i0 + 1u;
        const u32 i2 = i0 + 2u;
        const u32 i3 = i0 + 3u;
        indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
        indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
    }

    const usize vb_bytes = verts.size() * sizeof(MeshVertex3D);
    const usize ib_bytes = indices.size() * sizeof(u32);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_vb, impl_->mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_ib, impl_->mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts.data(), vb_bytes);
    impl_->context->Unmap(impl_->mesh_vb.Get(), 0u);

    if (FAILED(impl_->context->Map(impl_->mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices.data(), ib_bytes);
    impl_->context->Unmap(impl_->mesh_ib.Get(), 0u);

    const f32 aspect = static_cast<f32>(std::max(impl_->vp_width, 1u)) / static_cast<f32>(std::max(impl_->vp_height, 1u));
    impl_->last_cam_near_z = std::max(cam.near_z, 0.001f);
    impl_->last_cam_far_z = std::max(cam.far_z, impl_->last_cam_near_z + 0.1f);
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);

    MeshCB mesh_cb_data{};
    mesh_cb_data.model = Mat4::identity();
    mesh_cb_data.view_proj = Mat4::multiply(view, proj);
    mesh_cb_data.cam_pos_x = cam.pos.x;
    mesh_cb_data.cam_pos_y = cam.pos.y;
    mesh_cb_data.cam_pos_z = cam.pos.z;
    mesh_cb_data.alpha_cutoff = -1.0f;
    mesh_cb_data.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(AlphaMode3D::Blend));
    mesh_cb_data.shading_mode = static_cast<f32>(static_cast<u32>(ShadingMode3D::Unlit));
    mesh_cb_data.uv_scale_x = 1.0f;
    mesh_cb_data.uv_scale_y = 1.0f;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &mesh_cb_data, sizeof(mesh_cb_data));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ID3D11BlendState* blend_state = (blend == BlendMode::Additive)
                                        ? impl_->additive_blend_state.Get()
                                        : impl_->alpha_blend_state.Get();
    impl_->context->OMSetBlendState(blend_state, blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(MeshVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->mesh_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        impl_->resolve_texture_srv(texture_id),
        impl_->white_srv.Get(),
        impl_->white_srv.Get(),
        impl_->shadow_srv.Get(),
        impl_->white_srv.Get(),
    };
    ID3D11SamplerState* samps[3] = {
        impl_->resolve_texture_sampler(texture_id),
        impl_->sampler_shadow_pcf.Get(),
        impl_->sampler_linear_clamp.Get(),
    };

    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->mesh_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->mesh_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 5u, srvs);
    impl_->context->PSSetSamplers(0u, 3u, samps);
    impl_->context->DrawIndexed(static_cast<UINT>(indices.size()), 0u, 0);

    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
    impl_->stats.triangles_3d += static_cast<u32>(indices.size() / 3u);
    impl_->frame_finalized = false;
}

// ============================================================================
// 3D Debug Wireframes (Boxes, Lines & Wire Spheres)
// ============================================================================

void Dx11Renderer::draw_3d_debug_box(const Camera3D& cam,
                                     Vec3 min_p,
                                     Vec3 max_p,
                                     f32 r,
                                     f32 g,
                                     f32 b) {
    if (!is_initialized()) {
        return;
    }

    const DebugVertex3D c000{min_p.x, min_p.y, min_p.z, r, g, b};
    const DebugVertex3D c100{max_p.x, min_p.y, min_p.z, r, g, b};
    const DebugVertex3D c110{max_p.x, max_p.y, min_p.z, r, g, b};
    const DebugVertex3D c010{min_p.x, max_p.y, min_p.z, r, g, b};
    const DebugVertex3D c001{min_p.x, min_p.y, max_p.z, r, g, b};
    const DebugVertex3D c101{max_p.x, min_p.y, max_p.z, r, g, b};
    const DebugVertex3D c111{max_p.x, max_p.y, max_p.z, r, g, b};
    const DebugVertex3D c011{min_p.x, max_p.y, max_p.z, r, g, b};

    const DebugVertex3D verts[24] = {
        // Bottom face
        c000, c100, c100, c101, c101, c001, c001, c000,
        // Top face
        c010, c110, c110, c111, c111, c011, c011, c010,
        // Vertical pillars
        c000, c010, c100, c110, c101, c111, c001, c011,
    };

    impl_->draw_3d_lines_internal(cam, verts, 24u);
}

void Dx11Renderer::draw_3d_line(const Camera3D& cam,
                                Vec3 a,
                                Vec3 b,
                                f32 r,
                                f32 g,
                                f32 b_col) {
    if (!is_initialized() ||
        !std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
        !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_col)) {
        return;
    }
    const DebugVertex3D verts[2] = {
        {a.x, a.y, a.z, r, g, b_col},
        {b.x, b.y, b.z, r, g, b_col},
    };
    impl_->draw_3d_lines_internal(cam, verts, 2u);
}

void Dx11Renderer::draw_3d_sphere_wire(const Camera3D& cam,
                                       Vec3 center,
                                       f32 radius,
                                       f32 r,
                                       f32 g,
                                       f32 b_col,
                                       u32 segments) {
    if (!is_initialized() ||
        !std::isfinite(center.x) || !std::isfinite(center.y) || !std::isfinite(center.z) ||
        !std::isfinite(radius) || radius <= 0.0f ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_col)) {
        return;
    }
    const u32 segs = std::clamp(segments, 4u, 128u);
    std::vector<DebugVertex3D> verts;
    verts.reserve(static_cast<usize>(segs) * 6u);
    const f32 step = (2.0f * kPi) / static_cast<f32>(segs);
    for (u32 i = 0u; i < segs; ++i) {
        const f32 a0 = static_cast<f32>(i) * step;
        const f32 a1 = static_cast<f32>(i + 1u) * step;
        const f32 c0 = std::cos(a0) * radius;
        const f32 s0 = std::sin(a0) * radius;
        const f32 c1 = std::cos(a1) * radius;
        const f32 s1 = std::sin(a1) * radius;

        // XY circle
        verts.push_back({center.x + c0, center.y + s0, center.z, r, g, b_col});
        verts.push_back({center.x + c1, center.y + s1, center.z, r, g, b_col});
        // XZ circle
        verts.push_back({center.x + c0, center.y, center.z + s0, r, g, b_col});
        verts.push_back({center.x + c1, center.y, center.z + s1, r, g, b_col});
        // YZ circle
        verts.push_back({center.x, center.y + c0, center.z + s0, r, g, b_col});
        verts.push_back({center.x, center.y + c1, center.z + s1, r, g, b_col});
    }
    impl_->draw_3d_lines_internal(cam, verts.data(), static_cast<u32>(verts.size()));
}

#else  // !GEAI_PLATFORM_WINDOWS

// ============================================================================
// Non-Windows 3D Rendering Stubs
// ============================================================================

void Dx11Renderer::draw_skybox_3d(const Camera3D& /*cam*/) {}
void Dx11Renderer::begin_shadow_pass(const ShadowConfig3D& /*cfg*/) {}
void Dx11Renderer::draw_shadow_caster(const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_shadow_caster_instanced(const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/) {}
void Dx11Renderer::draw_shadow_caster_skinned(const SkinnedVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::end_shadow_pass() {}
void Dx11Renderer::draw_3d_mesh(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/, u32 /*texture_id*/) {}
void Dx11Renderer::draw_3d_mesh_pbr(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_mesh_instanced(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/) {}
void Dx11Renderer::draw_3d_mesh_skinned(const Camera3D& /*cam*/, const SkinnedVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_billboards(const Camera3D& /*cam*/, const Billboard3D* /*billboards*/, u32 /*count*/) {}
void Dx11Renderer::draw_3d_decals(const Camera3D& /*cam*/, const Decal3D* /*decals*/, u32 /*count*/, const Vec3& /*light_dir*/, const PointLight3D* /*point_lights*/, u32 /*point_light_count*/) {}
void Dx11Renderer::draw_3d_water(const Camera3D& /*cam*/, const WaterPlane3D& /*water*/, Vec3 /*light_dir*/) {}
void Dx11Renderer::draw_3d_trail(const Camera3D& /*cam*/, const TrailPoint3D* /*points*/, u32 /*point_count*/, u32 /*texture_id*/, BlendMode /*blend*/) {}
void Dx11Renderer::draw_3d_debug_box(const Camera3D& /*cam*/, Vec3 /*min_p*/, Vec3 /*max_p*/, f32 /*r*/, f32 /*g*/, f32 /*b*/) {}
void Dx11Renderer::draw_3d_line(const Camera3D& /*cam*/, Vec3 /*a*/, Vec3 /*b*/, f32 /*r*/, f32 /*g*/, f32 /*b_col*/) {}
void Dx11Renderer::draw_3d_sphere_wire(const Camera3D& /*cam*/, Vec3 /*center*/, f32 /*radius*/, f32 /*r*/, f32 /*g*/, f32 /*b_col*/, u32 /*segments*/) {}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu
