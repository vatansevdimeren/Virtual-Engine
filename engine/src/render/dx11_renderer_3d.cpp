#include "dx11_internal.hpp"

namespace geai::gpu {

#if GEAI_PLATFORM_WINDOWS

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

const Mat4& Dx11Renderer::Impl::get_or_compute_view_proj(const Camera3D& cam) noexcept {
    if (cam_vp_valid &&
        cached_vp_w == vp_width && cached_vp_h == vp_height &&
        cached_cam.pos.x == cam.pos.x && cached_cam.pos.y == cam.pos.y && cached_cam.pos.z == cam.pos.z &&
        cached_cam.target.x == cam.target.x && cached_cam.target.y == cam.target.y && cached_cam.target.z == cam.target.z &&
        cached_cam.up.x == cam.up.x && cached_cam.up.y == cam.up.y && cached_cam.up.z == cam.up.z &&
        cached_cam.fov_deg == cam.fov_deg &&
        cached_cam.near_z == cam.near_z && cached_cam.far_z == cam.far_z) {
        return cached_view_proj;
    }
    const f32 aspect = static_cast<f32>(std::max(vp_width, 1u)) / static_cast<f32>(std::max(vp_height, 1u));
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    cached_view_proj = Mat4::multiply(view, proj);
    cached_cam = cam;
    cached_vp_w = vp_width;
    cached_vp_h = vp_height;
    cam_vp_valid = true;
    return cached_view_proj;
}

u32 Dx11Renderer::Impl::upload_and_bind_spot_lights_ps() {
    if (!spot_lights_cb) {
        return 0u;
    }
    if (spot_lights_dirty) {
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
            cached_active_spots = active_sl;
            spot_lights_dirty = false;
        }
    }
    ID3D11Buffer* ps_spot_cb[1] = {spot_lights_cb.Get()};
    context->PSSetConstantBuffers(3u, 1u, ps_spot_cb);
    return cached_active_spots;
}

void Dx11Renderer::Impl::draw_3d_mesh_instanced_buffers(const Camera3D& cam,
                                                        ID3D11Buffer* vb,
                                                        ID3D11Buffer* ib,
                                                        u32 index_count,
                                                        const MeshInstance3D* instances,
                                                        u32 instance_count,
                                                        const Material3D& material,
                                                        Vec3 light_dir,
                                                        const PointLight3D* lights,
                                                        u32 light_count,
                                                        bool depth_write,
                                                        bool clamp_albedo_sampler) {
    if (!initialized || !vb || !ib || index_count < 3u ||
        instances == nullptr || instance_count == 0u) {
        return;
    }

    const usize inst_bytes = static_cast<usize>(instance_count) * sizeof(MeshInstance3D);
    if (!ensure_dynamic_buffer(device.Get(), mesh_inst_vb, mesh_inst_vb_cap, inst_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(mesh_inst_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, instances, inst_bytes);
    context->Unmap(mesh_inst_vb.Get(), 0u);

    const Mat4& vp = get_or_compute_view_proj(cam);
    const Vec3 norm_light = vec3_normalize(light_dir);
    const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    MeshCB cb{};
    cb.model = Mat4::identity();
    cb.view_proj = vp;
    cb.light_view_proj = light_view_proj;
    cb.light_dir_x = norm_light.x;
    cb.light_dir_y = norm_light.y;
    cb.light_dir_z = norm_light.z;
    cb.ambient = has_dir_light_3d ? dir_light_3d.ambient : 0.22f;
    cb.point_light_count = static_cast<f32>(active_pl);
    cb.cam_pos_x = cam.pos.x;
    cb.cam_pos_y = cam.pos.y;
    cb.cam_pos_z = cam.pos.z;
    cb.fog_r = fog_3d.r;
    cb.fog_g = fog_3d.g;
    cb.fog_b = fog_3d.b;
    cb.fog_enabled = fog_3d.enabled ? 1.0f : 0.0f;
    cb.fog_start = fog_3d.start;
    cb.fog_end = fog_3d.end;
    cb.pbr_roughness = material.roughness;
    cb.pbr_metallic = material.metallic;
    cb.pbr_emissive = material.emissive;
    cb.pbr_normal_scale = material.normal_scale;
    cb.has_normal_map = is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    cb.has_orm_map = is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    cb.shadow_enabled = shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = shadow_cfg.bias;
    cb.shadow_strength = shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
    cb.has_emissive_map = is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    last_cam_near_z = std::max(cam.near_z, 0.001f);
    last_cam_far_z = std::max(cam.far_z, last_cam_near_z + 0.1f);
    cb.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    cb.debug_view_mode = static_cast<f32>(static_cast<u32>(debug_view_mode));
    cb.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(material.alpha_mode));
    cb.uv_scale_x = material.uv_scale_x;
    cb.uv_scale_y = material.uv_scale_y;
    cb.uv_offset_x = material.uv_offset_x;
    cb.uv_offset_y = material.uv_offset_y;
    cb.dir_light_r = has_dir_light_3d ? dir_light_3d.r : 1.0f;
    cb.dir_light_g = has_dir_light_3d ? dir_light_3d.g : 1.0f;
    cb.dir_light_b = has_dir_light_3d ? dir_light_3d.b : 1.0f;
    cb.dir_light_intensity = has_dir_light_3d ? dir_light_3d.intensity : 1.0f;
    cb.shading_mode = static_cast<f32>(material.shading_mode);
    for (u32 i = 0; i < active_pl; ++i) {
        cb.point_lights[i].pos_x = lights[i].pos.x;
        cb.point_lights[i].pos_y = lights[i].pos.y;
        cb.point_lights[i].pos_z = lights[i].pos.z;
        cb.point_lights[i].radius = lights[i].radius;
        cb.point_lights[i].r = lights[i].r;
        cb.point_lights[i].g = lights[i].g;
        cb.point_lights[i].b = lights[i].b;
        cb.point_lights[i].intensity = lights[i].intensity;
    }

    if (FAILED(context->Map(mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    context->Unmap(mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* target_rtv = hdr_rtv.Get();
    context->OMSetRenderTargets(1u, &target_rtv, dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = depth_write && (material.alpha_mode != AlphaMode3D::Blend);
    ID3D11BlendState* bs = (material.alpha_mode == AlphaMode3D::Opaque)
                               ? opaque_blend_state.Get()
                               : alpha_blend_state.Get();
    context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
    context->OMSetDepthStencilState(
        use_depth_write ? depth_enabled_state.Get() : depth_read_only_state.Get(), 0u);
    context->RSSetState(resolve_3d_rasterizer(material));

    const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
    const UINT offsets[2] = {0u, 0u};
    ID3D11Buffer* vbs[2] = {vb, mesh_inst_vb.Get()};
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
    context->IASetIndexBuffer(ib, DXGI_FORMAT_R32_UINT, 0u);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetConstantBuffers(0u, 1u, cbs);
    context->PSSetConstantBuffers(0u, 1u, cbs);
    const u32 active_sl = upload_and_bind_spot_lights_ps();
    context->VSSetShader(mesh_inst_vs.Get(), nullptr, 0u);
    context->PSSetShader(mesh_ps.Get(), nullptr, 0u);
    context->PSSetShaderResources(0u, 5u, srvs);
    context->PSSetSamplers(0u, 3u, samps);
    context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);

    stats.triangles_3d += (index_count / 3u) * instance_count;
    stats.lights_active = std::max(stats.lights_active, active_pl + active_sl);
    frame_finalized = false;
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
    if (!ensure_dynamic_buffer(device.Get(), mesh_vb, mesh_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER) ||
        !ensure_dynamic_buffer(device.Get(), mesh_ib, mesh_ib_cap, ib_bytes, D3D11_BIND_INDEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(mesh_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, verts, vb_bytes);
    context->Unmap(mesh_vb.Get(), 0u);

    if (FAILED(context->Map(mesh_ib.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, indices, ib_bytes);
    context->Unmap(mesh_ib.Get(), 0u);

    draw_3d_mesh_instanced_buffers(cam, mesh_vb.Get(), mesh_ib.Get(), index_count,
                                   instances, instance_count, material, light_dir,
                                   lights, light_count, depth_write, clamp_albedo_sampler);
}

void Dx11Renderer::Impl::draw_3d_mesh_skinned_buffers(const Camera3D& cam,
                                                      ID3D11Buffer* vb,
                                                      ID3D11Buffer* ib,
                                                      u32 index_count,
                                                      const Mat4* bone_matrices,
                                                      u32 bone_count,
                                                      const Material3D& material,
                                                      Vec3 light_dir,
                                                      const PointLight3D* lights,
                                                      u32 light_count,
                                                      const Mat4* model_matrix) {
    if (!initialized || !vb || !ib || index_count < 3u) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    BonePaletteCB bcb{};
    const u32 active_bones = (bone_matrices != nullptr) ? std::min(bone_count, kMaxBones) : 0u;
    for (u32 i = 0u; i < kMaxBones; ++i) {
        bcb.bones[i] = (i < active_bones) ? bone_matrices[i] : Mat4::identity();
    }
    if (FAILED(context->Map(bone_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
    context->Unmap(bone_cb.Get(), 0u);

    last_cam_near_z = std::max(cam.near_z, 0.001f);
    last_cam_far_z = std::max(cam.far_z, last_cam_near_z + 0.1f);
    const Mat4& vp = get_or_compute_view_proj(cam);
    const Vec3 norm_light = vec3_normalize(light_dir);
    const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.view_proj = vp;
    cb.light_view_proj = light_view_proj;
    cb.light_dir_x = norm_light.x; cb.light_dir_y = norm_light.y; cb.light_dir_z = norm_light.z;
    cb.ambient = has_dir_light_3d ? dir_light_3d.ambient : 0.22f;
    cb.point_light_count = static_cast<f32>(active_pl);
    cb.cam_pos_x = cam.pos.x; cb.cam_pos_y = cam.pos.y; cb.cam_pos_z = cam.pos.z;
    cb.fog_r = fog_3d.r; cb.fog_g = fog_3d.g; cb.fog_b = fog_3d.b;
    cb.fog_enabled = fog_3d.enabled ? 1.0f : 0.0f;
    cb.fog_start = fog_3d.start; cb.fog_end = fog_3d.end;
    cb.pbr_roughness = material.roughness;
    cb.pbr_metallic = material.metallic;
    cb.pbr_emissive = material.emissive;
    cb.pbr_normal_scale = material.normal_scale;
    cb.has_normal_map = is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    cb.has_orm_map = is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    cb.shadow_enabled = shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = shadow_cfg.bias;
    cb.shadow_strength = shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
    cb.has_emissive_map = is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    cb.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    cb.debug_view_mode = static_cast<f32>(static_cast<u32>(debug_view_mode));
    cb.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(material.alpha_mode));
    cb.uv_scale_x = material.uv_scale_x;
    cb.uv_scale_y = material.uv_scale_y;
    cb.uv_offset_x = material.uv_offset_x;
    cb.uv_offset_y = material.uv_offset_y;
    cb.dir_light_r = has_dir_light_3d ? dir_light_3d.r : 1.0f;
    cb.dir_light_g = has_dir_light_3d ? dir_light_3d.g : 1.0f;
    cb.dir_light_b = has_dir_light_3d ? dir_light_3d.b : 1.0f;
    cb.dir_light_intensity = has_dir_light_3d ? dir_light_3d.intensity : 1.0f;
    cb.shading_mode = static_cast<f32>(material.shading_mode);
    for (u32 i = 0; i < active_pl; ++i) {
        cb.point_lights[i].pos_x = lights[i].pos.x; cb.point_lights[i].pos_y = lights[i].pos.y; cb.point_lights[i].pos_z = lights[i].pos.z;
        cb.point_lights[i].radius = lights[i].radius;
        cb.point_lights[i].r = lights[i].r; cb.point_lights[i].g = lights[i].g; cb.point_lights[i].b = lights[i].b;
        cb.point_lights[i].intensity = lights[i].intensity;
    }

    if (FAILED(context->Map(mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    context->Unmap(mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* target_rtv = hdr_rtv.Get();
    context->OMSetRenderTargets(1u, &target_rtv, dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = (material.alpha_mode != AlphaMode3D::Blend);
    ID3D11BlendState* bs = (material.alpha_mode == AlphaMode3D::Opaque)
                               ? opaque_blend_state.Get()
                               : alpha_blend_state.Get();
    context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
    context->OMSetDepthStencilState(
        use_depth_write ? depth_enabled_state.Get() : depth_read_only_state.Get(), 0u);
    context->RSSetState(resolve_3d_rasterizer(material));

    const UINT stride = sizeof(SkinnedVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {vb};
    ID3D11Buffer* vs_cbs[2] = {mesh_cb.Get(), bone_cb.Get()};
    ID3D11Buffer* ps_cbs[1] = {mesh_cb.Get()};
    ID3D11ShaderResourceView* srvs[5] = {
        resolve_texture_srv(material.albedo_tex_id),
        resolve_texture_srv(material.normal_tex_id),
        resolve_texture_srv(material.orm_tex_id),
        shadow_srv.Get(),
        resolve_texture_srv(material.emissive_tex_id),
    };
    ID3D11SamplerState* samps[3] = {
        resolve_texture_sampler_wrap(material.albedo_tex_id),
        sampler_shadow_pcf.Get(),
        sampler_aniso_wrap.Get(),
    };

    context->IASetInputLayout(mesh_skinned_layout.Get());
    context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    context->IASetIndexBuffer(ib, DXGI_FORMAT_R32_UINT, 0u);
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetConstantBuffers(0u, 2u, vs_cbs);
    context->PSSetConstantBuffers(0u, 1u, ps_cbs);
    const u32 active_sl = upload_and_bind_spot_lights_ps();
    context->VSSetShader(mesh_skinned_vs.Get(), nullptr, 0u);
    context->PSSetShader(mesh_ps.Get(), nullptr, 0u);
    context->PSSetShaderResources(0u, 5u, srvs);
    context->PSSetSamplers(0u, 3u, samps);
    context->DrawIndexed(index_count, 0u, 0);

    stats.triangles_3d += index_count / 3u;
    stats.lights_active = std::max(stats.lights_active, active_pl + active_sl);
    frame_finalized = false;
}

u32 Dx11Renderer::create_static_mesh_3d(const MeshVertex3D* verts,
                                        u32 vert_count,
                                        const u32* indices,
                                        u32 index_count) {
    if (!is_initialized() || !verts || vert_count == 0u || !indices || index_count < 3u) {
        return 0u;
    }
    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(MeshVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (vb_bytes > static_cast<usize>(std::numeric_limits<UINT>::max()) ||
        ib_bytes > static_cast<usize>(std::numeric_limits<UINT>::max())) {
        return 0u;
    }
    GpuStaticMesh entry{};
    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = static_cast<UINT>(vb_bytes);
    vbd.Usage = D3D11_USAGE_IMMUTABLE;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vsd{};
    vsd.pSysMem = verts;

    D3D11_BUFFER_DESC ibd{};
    ibd.ByteWidth = static_cast<UINT>(ib_bytes);
    ibd.Usage = D3D11_USAGE_IMMUTABLE;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA isd{};
    isd.pSysMem = indices;

    if (FAILED(impl_->device->CreateBuffer(&vbd, &vsd, entry.vb.GetAddressOf())) ||
        FAILED(impl_->device->CreateBuffer(&ibd, &isd, entry.ib.GetAddressOf()))) {
        return 0u;
    }
    entry.vert_count = vert_count;
    entry.index_count = index_count;
    entry.alive = true;
    impl_->static_meshes.push_back(std::move(entry));
    return static_cast<u32>(impl_->static_meshes.size());
}

u32 Dx11Renderer::create_static_skinned_mesh_3d(const SkinnedVertex3D* verts,
                                                u32 vert_count,
                                                const u32* indices,
                                                u32 index_count) {
    if (!is_initialized() || !verts || vert_count == 0u || !indices || index_count < 3u) {
        return 0u;
    }
    const usize vb_bytes = static_cast<usize>(vert_count) * sizeof(SkinnedVertex3D);
    const usize ib_bytes = static_cast<usize>(index_count) * sizeof(u32);
    if (vb_bytes > static_cast<usize>(std::numeric_limits<UINT>::max()) ||
        ib_bytes > static_cast<usize>(std::numeric_limits<UINT>::max())) {
        return 0u;
    }
    GpuStaticMesh entry{};
    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = static_cast<UINT>(vb_bytes);
    vbd.Usage = D3D11_USAGE_IMMUTABLE;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vsd{};
    vsd.pSysMem = verts;

    D3D11_BUFFER_DESC ibd{};
    ibd.ByteWidth = static_cast<UINT>(ib_bytes);
    ibd.Usage = D3D11_USAGE_IMMUTABLE;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA isd{};
    isd.pSysMem = indices;

    if (FAILED(impl_->device->CreateBuffer(&vbd, &vsd, entry.vb.GetAddressOf())) ||
        FAILED(impl_->device->CreateBuffer(&ibd, &isd, entry.ib.GetAddressOf()))) {
        return 0u;
    }
    entry.vert_count = vert_count;
    entry.index_count = index_count;
    entry.alive = true;
    impl_->static_skinned_meshes.push_back(std::move(entry));
    return static_cast<u32>(impl_->static_skinned_meshes.size());
}

bool Dx11Renderer::is_static_mesh_3d_valid(u32 mesh_gpu_id) const noexcept {
    if (!is_initialized() || mesh_gpu_id == 0u) return false;
    const usize idx = static_cast<usize>(mesh_gpu_id - 1u);
    return idx < impl_->static_meshes.size() && impl_->static_meshes[idx].alive;
}

bool Dx11Renderer::is_static_skinned_mesh_3d_valid(u32 mesh_gpu_id) const noexcept {
    if (!is_initialized() || mesh_gpu_id == 0u) return false;
    const usize idx = static_cast<usize>(mesh_gpu_id - 1u);
    return idx < impl_->static_skinned_meshes.size() && impl_->static_skinned_meshes[idx].alive;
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
    impl_->shadow_cfg = cfg;
    if (!cfg.enabled) {
        impl_->shadow_map_valid = false;
        return;
    }

    const Vec3 ldir = vec3_normalize(cfg.light_dir);
    const f32 half_size = std::max(cfg.ortho_half_size, 0.5f);
    const f32 dist = std::max(half_size * 1.6f, 20.0f);
    const f32 near_z = std::max(cfg.near_z, 0.1f);
    const f32 far_z = std::max(cfg.far_z, dist + half_size * 2.0f);
    const Vec3 up = (std::fabs(ldir.y) > 0.98f) ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
    const Vec3 z_axis = vec3_normalize({-ldir.x, -ldir.y, -ldir.z});
    const Vec3 x_axis = safe_right_axis(up, z_axis);
    const Vec3 y_axis = vec3_cross(z_axis, x_axis);
    const f32 world_units_per_texel = (half_size * 2.0f) / static_cast<f32>(kShadowMapSize);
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
    impl_->light_view_proj = Mat4::multiply(lview, lproj);
    impl_->shadow_map_valid = true;

    impl_->context->OMSetRenderTargets(0u, nullptr, impl_->shadow_dsv.Get());
    impl_->context->ClearDepthStencilView(impl_->shadow_dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0u);

    D3D11_VIEWPORT svp{};
    svp.Width = static_cast<f32>(kShadowMapSize);
    svp.Height = static_cast<f32>(kShadowMapSize);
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
    if (!is_initialized() || !impl_->shadow_map_valid || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u) {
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

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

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
    impl_->context->DrawIndexed(index_count, 0u, 0);
}

void Dx11Renderer::draw_shadow_caster_instanced(const MeshVertex3D* verts,
                                                u32 vert_count,
                                                const u32* indices,
                                                u32 index_count,
                                                const MeshInstance3D* instances,
                                                u32 instance_count) {
    if (!is_initialized() || !impl_->shadow_map_valid || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u || instances == nullptr || instance_count == 0u) {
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

    MeshCB cb{};
    cb.model = Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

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
    impl_->context->DrawIndexedInstanced(index_count, instance_count, 0u, 0, 0u);
}

void Dx11Renderer::draw_shadow_caster_skinned(const SkinnedVertex3D* verts,
                                              u32 vert_count,
                                              const u32* indices,
                                              u32 index_count,
                                              const Mat4* bone_matrices,
                                              u32 bone_count,
                                              const Mat4* model_matrix) {
    if (!is_initialized() || !impl_->shadow_map_valid || verts == nullptr || vert_count == 0u ||
        indices == nullptr || index_count < 3u) {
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

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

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
    impl_->context->DrawIndexed(index_count, 0u, 0);
}

void Dx11Renderer::draw_shadow_caster_static_instanced(u32 mesh_gpu_id,
                                                       const MeshInstance3D* instances,
                                                       u32 instance_count) {
    if (!is_static_mesh_3d_valid(mesh_gpu_id) || !impl_->shadow_map_valid ||
        instances == nullptr || instance_count == 0u) {
        return;
    }
    const auto& gm = impl_->static_meshes[static_cast<usize>(mesh_gpu_id - 1u)];
    const usize inst_bytes = static_cast<usize>(instance_count) * sizeof(MeshInstance3D);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->mesh_inst_vb, impl_->mesh_inst_vb_cap, inst_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->mesh_inst_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, instances, inst_bytes);
    impl_->context->Unmap(impl_->mesh_inst_vb.Get(), 0u);

    MeshCB cb{};
    cb.model = Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    const UINT strides[2] = {sizeof(MeshVertex3D), sizeof(MeshInstance3D)};
    const UINT offsets[2] = {0u, 0u};
    ID3D11Buffer* vbs[2] = {gm.vb.Get(), impl_->mesh_inst_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->mesh_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_inst_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 2u, vbs, strides, offsets);
    impl_->context->IASetIndexBuffer(gm.ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->shadow_inst_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);
    impl_->context->DrawIndexedInstanced(gm.index_count, instance_count, 0u, 0, 0u);
}

void Dx11Renderer::draw_shadow_caster_static_skinned(u32 mesh_gpu_id,
                                                     const Mat4* bone_matrices,
                                                     u32 bone_count,
                                                     const Mat4* model_matrix) {
    if (!is_static_skinned_mesh_3d_valid(mesh_gpu_id) || !impl_->shadow_map_valid) {
        return;
    }
    const auto& gm = impl_->static_skinned_meshes[static_cast<usize>(mesh_gpu_id - 1u)];
    D3D11_MAPPED_SUBRESOURCE mapped{};
    BonePaletteCB bcb{};
    const u32 active_bones = (bone_matrices != nullptr) ? std::min(bone_count, kMaxBones) : 0u;
    for (u32 i = 0u; i < kMaxBones; ++i) {
        bcb.bones[i] = (i < active_bones) ? bone_matrices[i] : Mat4::identity();
    }
    if (FAILED(impl_->context->Map(impl_->bone_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
    impl_->context->Unmap(impl_->bone_cb.Get(), 0u);

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.light_view_proj = impl_->light_view_proj;
    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    const UINT stride = sizeof(SkinnedVertex3D);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {gm.vb.Get()};
    ID3D11Buffer* vs_cbs[2] = {impl_->mesh_cb.Get(), impl_->bone_cb.Get()};
    impl_->context->IASetInputLayout(impl_->shadow_skinned_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(gm.ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 2u, vs_cbs);
    impl_->context->VSSetShader(impl_->shadow_skinned_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(nullptr, nullptr, 0u);
    impl_->context->DrawIndexed(gm.index_count, 0u, 0);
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
    impl_->last_cam_near_z = std::max(cam.near_z, 0.001f);
    impl_->last_cam_far_z = std::max(cam.far_z, impl_->last_cam_near_z + 0.1f);
    const Mat4 view = mat4_look_at_lh(cam.pos, cam.target, cam.up);
    const Mat4 proj = mat4_perspective_fov_lh(cam.fov_deg, aspect, cam.near_z, cam.far_z);
    const Vec3 norm_light = vec3_normalize(light_dir);
    const u32 active_pl = (lights != nullptr) ? std::min(light_count, kMaxPointLights3D) : 0u;

    MeshCB cb{};
    cb.model = (model_matrix != nullptr) ? *model_matrix : Mat4::identity();
    cb.view_proj = Mat4::multiply(view, proj);
    cb.light_view_proj = impl_->light_view_proj;
    cb.light_dir_x = norm_light.x;
    cb.light_dir_y = norm_light.y;
    cb.light_dir_z = norm_light.z;
    cb.ambient = impl_->has_dir_light_3d ? impl_->dir_light_3d.ambient : 0.22f;
    cb.point_light_count = static_cast<f32>(active_pl);
    cb.cam_pos_x = cam.pos.x;
    cb.cam_pos_y = cam.pos.y;
    cb.cam_pos_z = cam.pos.z;
    cb.fog_r = impl_->fog_3d.r;
    cb.fog_g = impl_->fog_3d.g;
    cb.fog_b = impl_->fog_3d.b;
    cb.fog_enabled = impl_->fog_3d.enabled ? 1.0f : 0.0f;
    cb.fog_start = impl_->fog_3d.start;
    cb.fog_end = impl_->fog_3d.end;
    cb.pbr_roughness = material.roughness;
    cb.pbr_metallic = material.metallic;
    cb.pbr_emissive = material.emissive;
    cb.pbr_normal_scale = material.normal_scale;
    cb.has_normal_map = impl_->is_texture_valid(material.normal_tex_id) ? 1.0f : 0.0f;
    cb.has_orm_map = impl_->is_texture_valid(material.orm_tex_id) ? 1.0f : 0.0f;
    cb.shadow_enabled = impl_->shadow_map_valid ? 1.0f : 0.0f;
    cb.shadow_bias = impl_->shadow_cfg.bias;
    cb.shadow_strength = impl_->shadow_cfg.strength;
    cb.inv_shadow_res = 1.0f / static_cast<f32>(kShadowMapSize);
    cb.has_emissive_map = impl_->is_texture_valid(material.emissive_tex_id) ? 1.0f : 0.0f;
    cb.alpha_cutoff = (material.alpha_mode == AlphaMode3D::Mask) ? material.alpha_cutoff : -1.0f;
    cb.debug_view_mode = static_cast<f32>(static_cast<u32>(impl_->debug_view_mode));
    cb.pbr_alpha_mode = static_cast<f32>(static_cast<u32>(material.alpha_mode));
    cb.uv_scale_x = material.uv_scale_x;
    cb.uv_scale_y = material.uv_scale_y;
    cb.uv_offset_x = material.uv_offset_x;
    cb.uv_offset_y = material.uv_offset_y;
    cb.dir_light_r = impl_->has_dir_light_3d ? impl_->dir_light_3d.r : 1.0f;
    cb.dir_light_g = impl_->has_dir_light_3d ? impl_->dir_light_3d.g : 1.0f;
    cb.dir_light_b = impl_->has_dir_light_3d ? impl_->dir_light_3d.b : 1.0f;
    cb.dir_light_intensity = impl_->has_dir_light_3d ? impl_->dir_light_3d.intensity : 1.0f;
    cb.shading_mode = static_cast<f32>(material.shading_mode);
    for (u32 i = 0; i < active_pl; ++i) {
        cb.point_lights[i].pos_x = lights[i].pos.x;
        cb.point_lights[i].pos_y = lights[i].pos.y;
        cb.point_lights[i].pos_z = lights[i].pos.z;
        cb.point_lights[i].radius = lights[i].radius;
        cb.point_lights[i].r = lights[i].r;
        cb.point_lights[i].g = lights[i].g;
        cb.point_lights[i].b = lights[i].b;
        cb.point_lights[i].intensity = lights[i].intensity;
    }

    if (FAILED(impl_->context->Map(impl_->mesh_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->mesh_cb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool use_depth_write = (material.alpha_mode != AlphaMode3D::Blend);
    ID3D11BlendState* bs = (material.alpha_mode == AlphaMode3D::Opaque)
                               ? impl_->opaque_blend_state.Get()
                               : impl_->alpha_blend_state.Get();
    impl_->context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(
        use_depth_write ? impl_->depth_enabled_state.Get() : impl_->depth_read_only_state.Get(), 0u);
    impl_->context->RSSetState(impl_->resolve_3d_rasterizer(material));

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
    const u32 active_sl = impl_->upload_and_bind_spot_lights_ps();
    impl_->context->VSSetShader(impl_->mesh_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->mesh_ps.Get(), nullptr, 0u);
    impl_->context->PSSetShaderResources(0u, 5u, srvs);
    impl_->context->PSSetSamplers(0u, 3u, samps);
    impl_->context->DrawIndexed(index_count, 0u, 0);

    impl_->stats.triangles_3d += index_count / 3u;
    impl_->stats.lights_active = std::max(impl_->stats.lights_active, active_pl + active_sl);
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

    impl_->draw_3d_mesh_skinned_buffers(cam, impl_->mesh_skinned_vb.Get(), impl_->mesh_ib.Get(), index_count,
                                        bone_matrices, bone_count, material, light_dir,
                                        lights, light_count, model_matrix);
}

void Dx11Renderer::draw_3d_static_mesh_instanced(const Camera3D& cam,
                                                 u32 mesh_gpu_id,
                                                 const MeshInstance3D* instances,
                                                 u32 instance_count,
                                                 const Material3D& material,
                                                 Vec3 light_dir,
                                                 const PointLight3D* lights,
                                                 u32 light_count) {
    if (!is_static_mesh_3d_valid(mesh_gpu_id)) {
        return;
    }
    const auto& gm = impl_->static_meshes[static_cast<usize>(mesh_gpu_id - 1u)];
    impl_->draw_3d_mesh_instanced_buffers(cam, gm.vb.Get(), gm.ib.Get(), gm.index_count,
                                          instances, instance_count, material, light_dir,
                                          lights, light_count, true, false);
}

void Dx11Renderer::draw_3d_static_mesh_skinned(const Camera3D& cam,
                                               u32 mesh_gpu_id,
                                               const Mat4* bone_matrices,
                                               u32 bone_count,
                                               const Material3D& material,
                                               Vec3 light_dir,
                                               const PointLight3D* lights,
                                               u32 light_count,
                                               const Mat4* model_matrix) {
    if (!is_static_skinned_mesh_3d_valid(mesh_gpu_id)) {
        return;
    }
    const auto& gm = impl_->static_skinned_meshes[static_cast<usize>(mesh_gpu_id - 1u)];
    impl_->draw_3d_mesh_skinned_buffers(cam, gm.vb.Get(), gm.ib.Get(), gm.index_count,
                                        bone_matrices, bone_count, material, light_dir,
                                        lights, light_count, model_matrix);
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

    auto& order = impl_->bb_order_scratch;
    order.resize(count);
    for (u32 i = 0u; i < count; ++i) {
        order[i] = i;
    }
    auto dist_sq_from_cam = [&](u32 idx) -> f32 {
        const Vec3 d = vec3_sub(billboards[idx].pos, cam.pos);
        return vec3_dot(d, d);
    };
    const auto alpha_end = std::stable_partition(order.begin(), order.end(), [&](u32 idx) {
        return billboards[idx].blend == BlendMode::Alpha;
    });
    std::stable_sort(order.begin(), alpha_end, [&](u32 a, u32 b) {
        return dist_sq_from_cam(a) > dist_sq_from_cam(b);
    });

    auto& gpu_bbs = impl_->bb_gpu_scratch;
    gpu_bbs.resize(count);
    for (u32 i = 0u; i < count; ++i) {
        const Billboard3D& bb = billboards[order[i]];
        gpu_bbs[i] = GpuBillboard3D{
            bb.pos.x, bb.pos.y, bb.pos.z, bb.size,
            bb.r, bb.g, bb.b, bb.a,
            bb.emissive,
            bb.rotation,
            bb.u0, bb.v0, bb.u1, bb.v1,
        };
    }

    const usize vb_bytes = gpu_bbs.size() * sizeof(GpuBillboard3D);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->bb_vb, impl_->bb_vb_cap, vb_bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->bb_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, gpu_bbs.data(), vb_bytes);
    impl_->context->Unmap(impl_->bb_vb.Get(), 0u);

    impl_->last_cam_near_z = std::max(cam.near_z, 0.001f);
    impl_->last_cam_far_z = std::max(cam.far_z, impl_->last_cam_near_z + 0.1f);
    const Mat4& vp = impl_->get_or_compute_view_proj(cam);
    const Vec3 fwd = vec3_normalize(vec3_sub(cam.target, cam.pos));
    const Vec3 right = safe_right_axis(cam.up, fwd);
    const Vec3 up = vec3_cross(fwd, right);

    BillboardCB bcb{};
    bcb.view_proj = vp;
    bcb.cam_right_x = right.x; bcb.cam_right_y = right.y; bcb.cam_right_z = right.z;
    bcb.cam_up_x = up.x; bcb.cam_up_y = up.y; bcb.cam_up_z = up.z;
    bcb.has_texture = impl_->is_texture_valid(billboards[order[0]].texture_id) ? 1.0f : 0.0f;
    if (FAILED(impl_->context->Map(impl_->bb_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) return;
    std::memcpy(mapped.pData, &bcb, sizeof(bcb));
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
        if (run_has_tex != bcb.has_texture) {
            bcb.has_texture = run_has_tex;
            if (SUCCEEDED(impl_->context->Map(impl_->bb_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, &bcb, sizeof(bcb));
                impl_->context->Unmap(impl_->bb_cb.Get(), 0u);
            }
        }
        ID3D11BlendState* bs = (mode == BlendMode::Additive) ? impl_->additive_blend_state.Get() : impl_->alpha_blend_state.Get();
        impl_->context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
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
    if (!impl_->decal_quad_vb || !impl_->decal_quad_ib) {
        std::vector<MeshVertex3D> quad_v;
        std::vector<u32> quad_i;
        build_plane_mesh(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, quad_v, quad_i);
        D3D11_BUFFER_DESC vbd{};
        vbd.ByteWidth = static_cast<UINT>(quad_v.size() * sizeof(MeshVertex3D));
        vbd.Usage = D3D11_USAGE_IMMUTABLE;
        vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        D3D11_SUBRESOURCE_DATA vsd{};
        vsd.pSysMem = quad_v.data();
        D3D11_BUFFER_DESC ibd{};
        ibd.ByteWidth = static_cast<UINT>(quad_i.size() * sizeof(u32));
        ibd.Usage = D3D11_USAGE_IMMUTABLE;
        ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
        D3D11_SUBRESOURCE_DATA isd{};
        isd.pSysMem = quad_i.data();
        if (FAILED(impl_->device->CreateBuffer(&vbd, &vsd, impl_->decal_quad_vb.GetAddressOf())) ||
            FAILED(impl_->device->CreateBuffer(&ibd, &isd, impl_->decal_quad_ib.GetAddressOf()))) {
            impl_->decal_quad_vb.Reset();
            impl_->decal_quad_ib.Reset();
            return;
        }
    }

    auto& insts = impl_->decal_inst_scratch;
    insts.resize(count);
    for (u32 i = 0u; i < count; ++i) {
        const auto& d = decals[i];
        const Mat4 s = Mat4::scale(std::max(d.width, 0.05f), 1.0f, std::max(d.depth, 0.05f));
        const Mat4 r = Mat4::rotation_y(d.rotation_y);
        const Mat4 t = Mat4::translation(d.pos.x, d.pos.y + 0.025f, d.pos.z);
        insts[i].model = Mat4::multiply(Mat4::multiply(s, r), t);
        insts[i].r = d.r;
        insts[i].g = d.g;
        insts[i].b = d.b;
        insts[i].a = d.a;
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
        impl_->draw_3d_mesh_instanced_buffers(cam,
                                              impl_->decal_quad_vb.Get(),
                                              impl_->decal_quad_ib.Get(),
                                              6u,
                                              insts.data() + run_start,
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
    if (!impl_->water_grid_vb || !impl_->water_grid_ib) {
        constexpr u32 kGrid = 24u;
        std::vector<MeshVertex3D> verts;
        std::vector<u32> indices;
        verts.reserve((kGrid + 1u) * (kGrid + 1u));
        indices.reserve(kGrid * kGrid * 6u);
        for (u32 z = 0u; z <= kGrid; ++z) {
            const f32 tz = static_cast<f32>(z) / static_cast<f32>(kGrid);
            for (u32 x = 0u; x <= kGrid; ++x) {
                const f32 tx = static_cast<f32>(x) / static_cast<f32>(kGrid);
                MeshVertex3D v{};
                // Normalized unit [-0.5..0.5] grid scaled in WaterVS via rect_params.
                v.px = tx - 0.5f;
                v.py = 0.0f;
                v.pz = tz - 0.5f;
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
        D3D11_BUFFER_DESC vbd{};
        vbd.ByteWidth = static_cast<UINT>(verts.size() * sizeof(MeshVertex3D));
        vbd.Usage = D3D11_USAGE_IMMUTABLE;
        vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        D3D11_SUBRESOURCE_DATA vsd{};
        vsd.pSysMem = verts.data();
        D3D11_BUFFER_DESC ibd{};
        ibd.ByteWidth = static_cast<UINT>(indices.size() * sizeof(u32));
        ibd.Usage = D3D11_USAGE_IMMUTABLE;
        ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
        D3D11_SUBRESOURCE_DATA isd{};
        isd.pSysMem = indices.data();
        if (FAILED(impl_->device->CreateBuffer(&vbd, &vsd, impl_->water_grid_vb.GetAddressOf())) ||
            FAILED(impl_->device->CreateBuffer(&ibd, &isd, impl_->water_grid_ib.GetAddressOf()))) {
            impl_->water_grid_vb.Reset();
            impl_->water_grid_ib.Reset();
            return;
        }
        impl_->water_grid_index_count = static_cast<u32>(indices.size());
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    impl_->last_cam_near_z = std::max(cam.near_z, 0.001f);
    impl_->last_cam_far_z = std::max(cam.far_z, impl_->last_cam_near_z + 0.1f);
    const Mat4& vp = impl_->get_or_compute_view_proj(cam);
    const Vec3 norm_light = vec3_normalize(light_dir);

    WaterCB wcb{};
    wcb.view_proj = vp;
    wcb.cam_pos_x = cam.pos.x; wcb.cam_pos_y = cam.pos.y; wcb.cam_pos_z = cam.pos.z;
    wcb.time_sec = water.time_sec;
    wcb.wave_amp = water.wave_amp; wcb.wave_freq = water.wave_freq; wcb.alpha = water.alpha;
    wcb.center_y = water.center.y;
    wcb.shallow_r = water.shallow_r; wcb.shallow_g = water.shallow_g; wcb.shallow_b = water.shallow_b;
    wcb.deep_r = water.deep_r; wcb.deep_g = water.deep_g; wcb.deep_b = water.deep_b;
    wcb.sun_dir_x = norm_light.x; wcb.sun_dir_y = norm_light.y; wcb.sun_dir_z = norm_light.z;
    wcb.center_x = water.center.x;
    wcb.center_z = water.center.z;
    wcb.width = std::max(water.width, 1.0f);
    wcb.depth = std::max(water.depth, 1.0f);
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
    ID3D11Buffer* vbs[1] = {impl_->water_grid_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->water_cb.Get()};
    impl_->context->IASetInputLayout(impl_->mesh_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetIndexBuffer(impl_->water_grid_ib.Get(), DXGI_FORMAT_R32_UINT, 0u);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->water_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->water_ps.Get(), nullptr, 0u);
    impl_->context->DrawIndexed(impl_->water_grid_index_count, 0u, 0);

    impl_->context->OMSetDepthStencilState(impl_->depth_enabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_cull_back.Get());
    impl_->stats.triangles_3d += impl_->water_grid_index_count / 3u;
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
void Dx11Renderer::draw_shadow_caster_static_instanced(u32 /*mesh_gpu_id*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/) {}
void Dx11Renderer::draw_shadow_caster_static_skinned(u32 /*mesh_gpu_id*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::end_shadow_pass() {}
u32 Dx11Renderer::create_static_mesh_3d(const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/) { return 0u; }
u32 Dx11Renderer::create_static_skinned_mesh_3d(const SkinnedVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/) { return 0u; }
bool Dx11Renderer::is_static_mesh_3d_valid(u32 /*mesh_gpu_id*/) const noexcept { return false; }
bool Dx11Renderer::is_static_skinned_mesh_3d_valid(u32 /*mesh_gpu_id*/) const noexcept { return false; }
void Dx11Renderer::draw_3d_mesh(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/, u32 /*texture_id*/) {}
void Dx11Renderer::draw_3d_mesh_pbr(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_mesh_instanced(const Camera3D& /*cam*/, const MeshVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/) {}
void Dx11Renderer::draw_3d_mesh_skinned(const Camera3D& /*cam*/, const SkinnedVertex3D* /*verts*/, u32 /*vert_count*/, const u32* /*indices*/, u32 /*index_count*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_static_mesh_instanced(const Camera3D& /*cam*/, u32 /*mesh_gpu_id*/, const MeshInstance3D* /*instances*/, u32 /*instance_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/) {}
void Dx11Renderer::draw_3d_static_mesh_skinned(const Camera3D& /*cam*/, u32 /*mesh_gpu_id*/, const Mat4* /*bone_matrices*/, u32 /*bone_count*/, const Material3D& /*material*/, Vec3 /*light_dir*/, const PointLight3D* /*lights*/, u32 /*light_count*/, const Mat4* /*model_matrix*/) {}
void Dx11Renderer::draw_3d_billboards(const Camera3D& /*cam*/, const Billboard3D* /*billboards*/, u32 /*count*/) {}
void Dx11Renderer::draw_3d_decals(const Camera3D& /*cam*/, const Decal3D* /*decals*/, u32 /*count*/, const Vec3& /*light_dir*/, const PointLight3D* /*point_lights*/, u32 /*point_light_count*/) {}
void Dx11Renderer::draw_3d_water(const Camera3D& /*cam*/, const WaterPlane3D& /*water*/, Vec3 /*light_dir*/) {}
void Dx11Renderer::draw_3d_debug_box(const Camera3D& /*cam*/, Vec3 /*min_p*/, Vec3 /*max_p*/, f32 /*r*/, f32 /*g*/, f32 /*b*/) {}
void Dx11Renderer::draw_3d_line(const Camera3D& /*cam*/, Vec3 /*a*/, Vec3 /*b*/, f32 /*r*/, f32 /*g*/, f32 /*b_col*/) {}
void Dx11Renderer::draw_3d_sphere_wire(const Camera3D& /*cam*/, Vec3 /*center*/, f32 /*radius*/, f32 /*r*/, f32 /*g*/, f32 /*b_col*/, u32 /*segments*/) {}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu
