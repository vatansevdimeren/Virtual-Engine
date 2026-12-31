#include "dx11_internal.hpp"

// ============================================================================
// dx11_renderer_2d.cpp — 2D Scene Rendering & Deferred Post-Tonemap UI Pass
// ============================================================================
// Handles:
//   - Instanced 2D quad batching with dynamic point lights and 2D occluders.
//   - 2D debug wireframe lines and AABBs.
//   - Screen-space UI primitives (rects, images, rounded rects, circle arcs)
//     and UTF-8 bitmap text queued into HudCmd to preserve exact submission
//     order in Pass 5 after tonemapping and bloom.
// ============================================================================

namespace geai::gpu {

#if GEAI_PLATFORM_WINDOWS

// ============================================================================
// Dx11Renderer::Impl — 2D Texture Binding & Deferred HUD / UI Passes
// ============================================================================

void Dx11Renderer::Impl::bind_quad_texture(u32 texture_id) {
    ID3D11ShaderResourceView* srv = white_srv.Get();
    ID3D11SamplerState* samp = sampler_point_clamp.Get();
    if (texture_id != 0u) {
        const usize idx = static_cast<usize>(texture_id - 1u);
        if (idx < textures.size() && textures[idx].alive && textures[idx].srv) {
            srv = textures[idx].srv.Get();
            samp = textures[idx].pixel_art ? sampler_point_clamp.Get() : sampler_linear_clamp.Get();
        }
    }
    context->PSSetShaderResources(0u, 1u, &srv);
    context->PSSetSamplers(0u, 1u, &samp);
}

void Dx11Renderer::Impl::draw_pending_hud() {
    if (pending_hud_cmds.empty() || !hud_vs || !hud_ps) {
        pending_hud_cmds.clear();
        pending_ui_rects.clear();
        pending_ui_tri_batches.clear();
        pending_ui_tris.clear();
        pending_texts.clear();
        return;
    }

    HudCB hcb{};
    hcb.inv_width = 1.0f / static_cast<f32>(std::max(width, 1u));
    hcb.inv_height = 1.0f / static_cast<f32>(std::max(height, 1u));
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(hud_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        pending_hud_cmds.clear();
        pending_ui_rects.clear();
        pending_ui_tri_batches.clear();
        pending_ui_tris.clear();
        pending_texts.clear();
        return;
    }
    std::memcpy(mapped.pData, &hcb, sizeof(hcb));
    context->Unmap(hud_cb.Get(), 0u);

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    context->OMSetBlendState(alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    context->OMSetDepthStencilState(depth_disabled_state.Get(), 0u);
    context->RSSetState(rast_no_cull.Get());

    ID3D11Buffer* cbs[1] = {hud_cb.Get()};
    context->IASetInputLayout(hud_layout.Get());
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetConstantBuffers(0u, 1u, cbs);
    context->VSSetShader(hud_vs.Get(), nullptr, 0u);
    context->PSSetShader(hud_ps.Get(), nullptr, 0u);

    const f32 atlas_lh = std::max(font_atlas.line_height, 1.0f);
    const detail::GlyphInfo* space_glyph = font_atlas.find_glyph(static_cast<u32>(' '));

    auto flush_batch = [&](ID3D11ShaderResourceView* srv, ID3D11SamplerState* samp) {
        if (hud_verts.empty()) {
            return;
        }
        if (!srv || !samp) {
            hud_verts.clear();
            return;
        }
        const usize bytes = hud_verts.size() * sizeof(TextVertex);
        if (!ensure_dynamic_buffer(device.Get(), hud_vb, hud_vb_cap, bytes, D3D11_BIND_VERTEX_BUFFER)) {
            hud_verts.clear();
            return;
        }
        if (FAILED(context->Map(hud_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            hud_verts.clear();
            return;
        }
        std::memcpy(mapped.pData, hud_verts.data(), bytes);
        context->Unmap(hud_vb.Get(), 0u);

        const UINT stride = sizeof(TextVertex);
        const UINT offset = 0u;
        ID3D11Buffer* vbs[1] = {hud_vb.Get()};
        context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
        context->PSSetShaderResources(0u, 1u, &srv);
        context->PSSetSamplers(0u, 1u, &samp);
        context->Draw(static_cast<UINT>(hud_verts.size()), 0u);
        hud_verts.clear();
    };

    // Flush contiguous HudCmd runs of identical kind/texture so submission order
    // (e.g. panel background -> border -> icon -> text) is preserved exactly.
    usize run_start = 0u;
    while (run_start < pending_hud_cmds.size()) {
        const HudCmd::Kind kind = pending_hud_cmds[run_start].kind;
        usize run_end = run_start + 1u;
        if (kind == HudCmd::Kind::Rect) {
            const u32 tex_id = pending_ui_rects[pending_hud_cmds[run_start].index].texture_id;
            while (run_end < pending_hud_cmds.size() &&
                   pending_hud_cmds[run_end].kind == HudCmd::Kind::Rect &&
                   pending_ui_rects[pending_hud_cmds[run_end].index].texture_id == tex_id) {
                ++run_end;
            }

            hud_verts.clear();
            hud_verts.reserve((run_end - run_start) * 6u);
            for (usize i = run_start; i < run_end; ++i) {
                const UiRectDraw& rc = pending_ui_rects[pending_hud_cmds[i].index];
                const f32 x0 = rc.x;
                const f32 y0 = rc.y;
                const f32 x1 = rc.x + rc.w;
                const f32 y1 = rc.y + rc.h;

                hud_verts.push_back(TextVertex{x0, y0, rc.u0, rc.v0, rc.r, rc.g, rc.b, rc.a});
                hud_verts.push_back(TextVertex{x1, y0, rc.u1, rc.v0, rc.r, rc.g, rc.b, rc.a});
                hud_verts.push_back(TextVertex{x1, y1, rc.u1, rc.v1, rc.r, rc.g, rc.b, rc.a});

                hud_verts.push_back(TextVertex{x0, y0, rc.u0, rc.v0, rc.r, rc.g, rc.b, rc.a});
                hud_verts.push_back(TextVertex{x1, y1, rc.u1, rc.v1, rc.r, rc.g, rc.b, rc.a});
                hud_verts.push_back(TextVertex{x0, y1, rc.u0, rc.v1, rc.r, rc.g, rc.b, rc.a});
            }
            ID3D11ShaderResourceView* srv = resolve_texture_srv(tex_id);
            ID3D11SamplerState* samp = (tex_id != 0u) ? resolve_texture_sampler(tex_id) : sampler_point_clamp.Get();
            flush_batch(srv, samp);
        } else if (kind == HudCmd::Kind::Triangles) {
            while (run_end < pending_hud_cmds.size() &&
                   pending_hud_cmds[run_end].kind == HudCmd::Kind::Triangles) {
                ++run_end;
            }
            hud_verts.clear();
            for (usize i = run_start; i < run_end; ++i) {
                const UiTriBatch& b = pending_ui_tri_batches[pending_hud_cmds[i].index];
                if (b.vertex_count > 0u && b.first_vertex + b.vertex_count <= pending_ui_tris.size()) {
                    hud_verts.insert(hud_verts.end(),
                                     pending_ui_tris.begin() + static_cast<std::ptrdiff_t>(b.first_vertex),
                                     pending_ui_tris.begin() + static_cast<std::ptrdiff_t>(b.first_vertex + b.vertex_count));
                }
            }
            flush_batch(white_srv.Get(), sampler_point_clamp.Get());
        } else {
            while (run_end < pending_hud_cmds.size() &&
                   pending_hud_cmds[run_end].kind == HudCmd::Kind::Text) {
                ++run_end;
            }

            hud_verts.clear();
            if (font_srv) {
                for (usize i = run_start; i < run_end; ++i) {
                    const TextDraw& td = pending_texts[pending_hud_cmds[i].index];
                    const f32 s = std::max(td.scale, 0.25f);
                    const f32 norm_s = s * (static_cast<f32>(detail::kGlyphH) / atlas_lh);
                    const f32 line_h = static_cast<f32>(detail::kGlyphH + 2u) * s;
                    const f32 tab_adv = (space_glyph && space_glyph->advance > 0.0f)
                                            ? (space_glyph->advance * norm_s * 4.0f)
                                            : (static_cast<f32>(detail::kGlyphW + 1u) * s * 4.0f);

                    f32 cur_x = td.x;
                    f32 cur_y = td.y;
                    usize off = 0u;
                    while (off < td.text.size()) {
                        const u32 cp = detail::decode_utf8_next(td.text, off);
                        if (cp == 0u || cp == static_cast<u32>('\r')) {
                            continue;
                        }
                        if (cp == static_cast<u32>('\n')) {
                            cur_x = td.x;
                            cur_y += line_h;
                            continue;
                        }
                        if (cp == static_cast<u32>('\t')) {
                            cur_x += tab_adv;
                            continue;
                        }
                        if (cp < 32u) {
                            continue;
                        }
                        const detail::GlyphInfo* g = font_atlas.find_glyph(cp);
                        if (!g) {
                            continue;
                        }
                        if (g->width > 0.0f && g->height > 0.0f) {
                            const f32 x0 = cur_x + g->x_offset * norm_s;
                            const f32 y0 = cur_y + g->y_offset * norm_s;
                            const f32 x1 = x0 + g->width * norm_s;
                            const f32 y1 = y0 + g->height * norm_s;

                            hud_verts.push_back(TextVertex{x0, y0, g->u0, g->v0, td.r, td.g, td.b, td.a});
                            hud_verts.push_back(TextVertex{x1, y0, g->u1, g->v0, td.r, td.g, td.b, td.a});
                            hud_verts.push_back(TextVertex{x1, y1, g->u1, g->v1, td.r, td.g, td.b, td.a});

                            hud_verts.push_back(TextVertex{x0, y0, g->u0, g->v0, td.r, td.g, td.b, td.a});
                            hud_verts.push_back(TextVertex{x1, y1, g->u1, g->v1, td.r, td.g, td.b, td.a});
                            hud_verts.push_back(TextVertex{x0, y1, g->u0, g->v1, td.r, td.g, td.b, td.a});
                        }
                        cur_x += g->advance * norm_s;
                    }
                }
            }
            flush_batch(font_srv.Get(), sampler_linear_clamp.Get());
        }

        run_start = run_end;
    }

    pending_hud_cmds.clear();
    pending_ui_rects.clear();
    pending_ui_tri_batches.clear();
    pending_ui_tris.clear();
    pending_texts.clear();
}

// ============================================================================
// 2D Instanced Quads, Dynamic Lights, Occluders & Debug Wireframes
// ============================================================================

void Dx11Renderer::draw_2d_scene(const Camera2D& cam,
                                 const Quad2D* quads,
                                 u32 quad_count,
                                 const PointLight2D* lights,
                                 u32 light_count,
                                 f32 ambient_intensity,
                                 const DebugBox2D* debug_boxes,
                                 u32 debug_count,
                                 const Occluder2D* occluders,
                                 u32 occluder_count) {
    if (!is_initialized()) {
        return;
    }

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const u32 active_lights = (lights != nullptr) ? std::min(light_count, kMaxPointLights) : 0u;
    const u32 active_occluders = (occluders != nullptr) ? std::min(occluder_count, kMaxOccluders2D) : 0u;

    SceneCB cb{};
    cb.cam_center_x = cam.center_x;
    cb.cam_center_y = cam.center_y;
    cb.cam_view_w = cam.view_width;
    cb.cam_view_h = cam.view_height;
    cb.ambient_intensity = ambient_intensity;
    cb.light_count = static_cast<f32>(active_lights);
    cb.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    cb.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));

    for (u32 i = 0; i < active_lights; ++i) {
        cb.lights[i].pos_x = lights[i].x;
        cb.lights[i].pos_y = lights[i].y;
        cb.lights[i].radius = lights[i].radius;
        cb.lights[i].intensity = lights[i].intensity;
        cb.lights[i].r = lights[i].r;
        cb.lights[i].g = lights[i].g;
        cb.lights[i].b = lights[i].b;
        cb.lights[i].pad = 0.0f;
    }

    cb.occluder_count = static_cast<f32>(active_occluders);
    for (u32 i = 0; i < active_occluders; ++i) {
        cb.occluders[i].min_x = occluders[i].min_x;
        cb.occluders[i].min_y = occluders[i].min_y;
        cb.occluders[i].max_x = occluders[i].max_x;
        cb.occluders[i].max_y = occluders[i].max_y;
    }

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->scene_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->scene_cb.Get(), 0u);

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    ID3D11Buffer* cbs[1] = {impl_->scene_cb.Get()};
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->PSSetConstantBuffers(0u, 1u, cbs);

    // Draw instanced 2D quads batched by (texture_id, blend) runs.
    if (quads != nullptr && quad_count > 0u) {
        const usize bytes = static_cast<usize>(quad_count) * sizeof(Quad2D);
        if (ensure_dynamic_buffer(impl_->device.Get(),
                                  impl_->quad_vb,
                                  impl_->quad_vb_cap,
                                  bytes,
                                  D3D11_BIND_VERTEX_BUFFER)) {
            if (SUCCEEDED(impl_->context->Map(impl_->quad_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, quads, bytes);
                impl_->context->Unmap(impl_->quad_vb.Get(), 0u);

                const UINT stride = sizeof(Quad2D);
                const UINT offset = 0u;
                ID3D11Buffer* vbs[1] = {impl_->quad_vb.Get()};
                impl_->context->IASetInputLayout(impl_->quad_layout.Get());
                impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
                impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                impl_->context->VSSetShader(impl_->quad_vs.Get(), nullptr, 0u);
                impl_->context->PSSetShader(
                    impl_->custom_quad_ps ? impl_->custom_quad_ps.Get() : impl_->default_quad_ps.Get(),
                    nullptr,
                    0u);

                u32 run_start = 0u;
                while (run_start < quad_count) {
                    const u32 tex_id = quads[run_start].texture_id;
                    const BlendMode mode = quads[run_start].blend;
                    u32 run_end = run_start + 1u;
                    while (run_end < quad_count &&
                           quads[run_end].texture_id == tex_id &&
                           quads[run_end].blend == mode) {
                        ++run_end;
                    }
                    ID3D11BlendState* bs = (mode == BlendMode::Additive)
                                               ? impl_->additive_blend_state.Get()
                                               : impl_->alpha_blend_state.Get();
                    impl_->context->OMSetBlendState(bs, blend_factor, 0xFFFFFFFFu);
                    impl_->bind_quad_texture(tex_id);
                    impl_->context->DrawInstanced(4u, run_end - run_start, 0u, run_start);
                    run_start = run_end;
                }
                impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);

                impl_->stats.quads_drawn += quad_count;
                impl_->stats.lights_active = active_lights;
            }
        }
    }

    // Draw debug wireframe boxes reusing persistent vector capacity.
    if (debug_boxes != nullptr && debug_count > 0u) {
        impl_->debug_verts.clear();
        const usize needed_verts = static_cast<usize>(debug_count) * 8u;
        if (impl_->debug_verts.capacity() < needed_verts) {
            impl_->debug_verts.reserve(needed_verts);
        }
        for (u32 i = 0; i < debug_count; ++i) {
            const DebugBox2D& b = debug_boxes[i];
            const DebugVertex bl{b.min_x, b.min_y, b.r, b.g, b.b};
            const DebugVertex br{b.max_x, b.min_y, b.r, b.g, b.b};
            const DebugVertex tr{b.max_x, b.max_y, b.r, b.g, b.b};
            const DebugVertex tl{b.min_x, b.max_y, b.r, b.g, b.b};
            impl_->debug_verts.push_back(bl);
            impl_->debug_verts.push_back(br);
            impl_->debug_verts.push_back(br);
            impl_->debug_verts.push_back(tr);
            impl_->debug_verts.push_back(tr);
            impl_->debug_verts.push_back(tl);
            impl_->debug_verts.push_back(tl);
            impl_->debug_verts.push_back(bl);
        }

        const usize bytes = impl_->debug_verts.size() * sizeof(DebugVertex);
        if (ensure_dynamic_buffer(impl_->device.Get(),
                                  impl_->debug_vb,
                                  impl_->debug_vb_cap,
                                  bytes,
                                  D3D11_BIND_VERTEX_BUFFER)) {
            if (SUCCEEDED(impl_->context->Map(impl_->debug_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
                std::memcpy(mapped.pData, impl_->debug_verts.data(), bytes);
                impl_->context->Unmap(impl_->debug_vb.Get(), 0u);

                const UINT stride = sizeof(DebugVertex);
                const UINT offset = 0u;
                ID3D11Buffer* vbs[1] = {impl_->debug_vb.Get()};
                impl_->context->IASetInputLayout(impl_->debug_layout.Get());
                impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
                impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
                impl_->context->VSSetShader(impl_->debug_vs.Get(), nullptr, 0u);
                impl_->context->PSSetShader(impl_->debug_ps.Get(), nullptr, 0u);
                impl_->context->Draw(static_cast<UINT>(impl_->debug_verts.size()), 0u);
            }
        }
    }

    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_2d_line(const Camera2D& cam,
                                f32 x0,
                                f32 y0,
                                f32 x1,
                                f32 y1,
                                f32 r,
                                f32 g,
                                f32 b_col) {
    if (!is_initialized() ||
        !std::isfinite(x0) || !std::isfinite(y0) ||
        !std::isfinite(x1) || !std::isfinite(y1) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b_col)) {
        return;
    }

    SceneCB cb{};
    cb.cam_center_x = cam.center_x;
    cb.cam_center_y = cam.center_y;
    cb.cam_view_w = cam.view_width;
    cb.cam_view_h = cam.view_height;
    cb.inv_width = 1.0f / static_cast<f32>(std::max(impl_->width, 1u));
    cb.inv_height = 1.0f / static_cast<f32>(std::max(impl_->height, 1u));

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(impl_->context->Map(impl_->scene_cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    impl_->context->Unmap(impl_->scene_cb.Get(), 0u);

    const DebugVertex verts[2] = {
        {x0, y0, r, g, b_col},
        {x1, y1, r, g, b_col},
    };
    const usize bytes = sizeof(verts);
    if (!ensure_dynamic_buffer(impl_->device.Get(), impl_->debug_vb, impl_->debug_vb_cap, bytes, D3D11_BIND_VERTEX_BUFFER)) {
        return;
    }
    if (FAILED(impl_->context->Map(impl_->debug_vb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
        return;
    }
    std::memcpy(mapped.pData, verts, bytes);
    impl_->context->Unmap(impl_->debug_vb.Get(), 0u);

    ID3D11RenderTargetView* hdr_rtv = impl_->hdr_rtv.Get();
    impl_->context->OMSetRenderTargets(1u, &hdr_rtv, impl_->dsv.Get());

    const f32 blend_factor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    impl_->context->OMSetBlendState(impl_->alpha_blend_state.Get(), blend_factor, 0xFFFFFFFFu);
    impl_->context->OMSetDepthStencilState(impl_->depth_disabled_state.Get(), 0u);
    impl_->context->RSSetState(impl_->rast_no_cull.Get());

    const UINT stride = sizeof(DebugVertex);
    const UINT offset = 0u;
    ID3D11Buffer* vbs[1] = {impl_->debug_vb.Get()};
    ID3D11Buffer* cbs[1] = {impl_->scene_cb.Get()};
    impl_->context->IASetInputLayout(impl_->debug_layout.Get());
    impl_->context->IASetVertexBuffers(0u, 1u, vbs, &stride, &offset);
    impl_->context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    impl_->context->VSSetConstantBuffers(0u, 1u, cbs);
    impl_->context->VSSetShader(impl_->debug_vs.Get(), nullptr, 0u);
    impl_->context->PSSetShader(impl_->debug_ps.Get(), nullptr, 0u);
    impl_->context->Draw(2u, 0u);

    impl_->frame_finalized = false;
}

// ============================================================================
// Immediate Screen-Space UI Rects & HUD Text Queue
// ============================================================================

void Dx11Renderer::draw_ui_rect_screen(f32 x_px,
                                       f32 y_px,
                                       f32 w_px,
                                       f32 h_px,
                                       f32 r,
                                       f32 g,
                                       f32 b,
                                       f32 a) {
    if (!is_initialized() ||
        !std::isfinite(x_px) || !std::isfinite(y_px) ||
        !std::isfinite(w_px) || !std::isfinite(h_px) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a) ||
        w_px <= 0.0f || h_px <= 0.0f) {
        return;
    }
    impl_->pending_hud_cmds.push_back(HudCmd{HudCmd::Kind::Rect, impl_->pending_ui_rects.size()});
    impl_->pending_ui_rects.push_back(UiRectDraw{x_px, y_px, w_px, h_px, r, g, b, a, 0u, 0.0f, 0.0f, 1.0f, 1.0f});
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_ui_image_screen(f32 x,
                                        f32 y,
                                        f32 w,
                                        f32 h,
                                        u32 texture_id,
                                        f32 u0,
                                        f32 v0,
                                        f32 u1,
                                        f32 v1,
                                        f32 r,
                                        f32 g,
                                        f32 b,
                                        f32 a) {
    if (!is_initialized() ||
        !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(w) || !std::isfinite(h) ||
        !std::isfinite(u0) || !std::isfinite(v0) ||
        !std::isfinite(u1) || !std::isfinite(v1) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a) ||
        w <= 0.0f || h <= 0.0f) {
        return;
    }
    impl_->pending_hud_cmds.push_back(HudCmd{HudCmd::Kind::Rect, impl_->pending_ui_rects.size()});
    impl_->pending_ui_rects.push_back(UiRectDraw{x, y, w, h, r, g, b, a, texture_id, u0, v0, u1, v1});
    impl_->frame_finalized = false;
}

void Dx11Renderer::draw_ui_rounded_rect_screen(f32 x,
                                               f32 y,
                                               f32 w,
                                               f32 h,
                                               f32 radius,
                                               f32 r,
                                               f32 g,
                                               f32 b,
                                               f32 a,
                                               f32 border_thickness,
                                               f32 br,
                                               f32 bg,
                                               f32 bb,
                                               f32 ba) {
    if (!is_initialized() ||
        !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(w) || !std::isfinite(h) ||
        !std::isfinite(radius) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a) ||
        !std::isfinite(border_thickness) ||
        !std::isfinite(br) || !std::isfinite(bg) || !std::isfinite(bb) || !std::isfinite(ba) ||
        w <= 0.0f || h <= 0.0f) {
        return;
    }

    constexpr u32 kCornerSegments = 6u;
    constexpr u32 kRingCount = kCornerSegments * 4u;

    auto build_perimeter = [](f32 rx, f32 ry, f32 rw, f32 rh, f32 corner_radius, f32 out_xy[kRingCount][2]) {
        const f32 clamped_radius = std::clamp(corner_radius, 0.0f, std::min(rw, rh) * 0.5f);
        const f32 corner_cx[4] = {
            rx + clamped_radius,
            rx + rw - clamped_radius,
            rx + rw - clamped_radius,
            rx + clamped_radius,
        };
        const f32 corner_cy[4] = {
            ry + clamped_radius,
            ry + clamped_radius,
            ry + rh - clamped_radius,
            ry + rh - clamped_radius,
        };
        const f32 start_angles[4] = {kPi, -kPi * 0.5f, 0.0f, kPi * 0.5f};
        for (u32 corner_idx = 0u; corner_idx < 4u; ++corner_idx) {
            for (u32 segment_index = 0u; segment_index < kCornerSegments; ++segment_index) {
                const f32 lerp_t = static_cast<f32>(segment_index) / static_cast<f32>(kCornerSegments - 1u);
                const f32 angle = start_angles[corner_idx] + lerp_t * (kPi * 0.5f);
                const u32 out_idx = corner_idx * kCornerSegments + segment_index;
                out_xy[out_idx][0] = corner_cx[corner_idx] + std::cos(angle) * clamped_radius;
                out_xy[out_idx][1] = corner_cy[corner_idx] + std::sin(angle) * clamped_radius;
            }
        }
    };

    const usize first_vert = impl_->pending_ui_tris.size();
    f32 outer_pts[kRingCount][2]{};
    build_perimeter(x, y, w, h, radius, outer_pts);

    const f32 border_px = std::clamp(border_thickness, 0.0f, std::min(w, h) * 0.5f);
    if (border_px > 0.0f && ba > 0.0f) {
        const f32 inner_w = std::max(w - border_px * 2.0f, 0.0f);
        const f32 inner_h = std::max(h - border_px * 2.0f, 0.0f);
        const f32 inner_radius = std::max(radius - border_px, 0.0f);
        f32 inner_pts[kRingCount][2]{};
        build_perimeter(x + border_px, y + border_px, inner_w, inner_h, inner_radius, inner_pts);

        // Border ring strip
        for (u32 vert_idx = 0u; vert_idx < kRingCount; ++vert_idx) {
            const u32 next_idx = (vert_idx + 1u) % kRingCount;
            impl_->pending_ui_tris.push_back(TextVertex{outer_pts[vert_idx][0], outer_pts[vert_idx][1], 0.0f, 0.0f, br, bg, bb, ba});
            impl_->pending_ui_tris.push_back(TextVertex{outer_pts[next_idx][0], outer_pts[next_idx][1], 0.0f, 0.0f, br, bg, bb, ba});
            impl_->pending_ui_tris.push_back(TextVertex{inner_pts[next_idx][0], inner_pts[next_idx][1], 0.0f, 0.0f, br, bg, bb, ba});

            impl_->pending_ui_tris.push_back(TextVertex{outer_pts[vert_idx][0], outer_pts[vert_idx][1], 0.0f, 0.0f, br, bg, bb, ba});
            impl_->pending_ui_tris.push_back(TextVertex{inner_pts[next_idx][0], inner_pts[next_idx][1], 0.0f, 0.0f, br, bg, bb, ba});
            impl_->pending_ui_tris.push_back(TextVertex{inner_pts[vert_idx][0], inner_pts[vert_idx][1], 0.0f, 0.0f, br, bg, bb, ba});
        }

        // Inner fill fan
        if (inner_w > 0.0f && inner_h > 0.0f && a > 0.0f) {
            const f32 center_x = x + w * 0.5f;
            const f32 center_y = y + h * 0.5f;
            for (u32 vert_idx = 0u; vert_idx < kRingCount; ++vert_idx) {
                const u32 next_idx = (vert_idx + 1u) % kRingCount;
                impl_->pending_ui_tris.push_back(TextVertex{center_x, center_y, 0.5f, 0.5f, r, g, b, a});
                impl_->pending_ui_tris.push_back(TextVertex{inner_pts[vert_idx][0], inner_pts[vert_idx][1], 0.0f, 0.0f, r, g, b, a});
                impl_->pending_ui_tris.push_back(TextVertex{inner_pts[next_idx][0], inner_pts[next_idx][1], 0.0f, 0.0f, r, g, b, a});
            }
        }
    } else if (a > 0.0f) {
        const f32 center_x = x + w * 0.5f;
        const f32 center_y = y + h * 0.5f;
        for (u32 vert_idx = 0u; vert_idx < kRingCount; ++vert_idx) {
            const u32 next_idx = (vert_idx + 1u) % kRingCount;
            impl_->pending_ui_tris.push_back(TextVertex{center_x, center_y, 0.5f, 0.5f, r, g, b, a});
            impl_->pending_ui_tris.push_back(TextVertex{outer_pts[vert_idx][0], outer_pts[vert_idx][1], 0.0f, 0.0f, r, g, b, a});
            impl_->pending_ui_tris.push_back(TextVertex{outer_pts[next_idx][0], outer_pts[next_idx][1], 0.0f, 0.0f, r, g, b, a});
        }
    }

    const usize added = impl_->pending_ui_tris.size() - first_vert;
    if (added > 0u) {
        impl_->pending_hud_cmds.push_back(HudCmd{HudCmd::Kind::Triangles, impl_->pending_ui_tri_batches.size()});
        impl_->pending_ui_tri_batches.push_back(UiTriBatch{first_vert, added});
        impl_->frame_finalized = false;
    }
}

void Dx11Renderer::draw_ui_circle_screen(f32 cx,
                                         f32 cy,
                                         f32 radius,
                                         f32 r,
                                         f32 g,
                                         f32 b,
                                         f32 a,
                                         f32 fill_fraction) {
    if (!is_initialized() ||
        !std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(radius) || !std::isfinite(fill_fraction) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a) ||
        radius <= 0.0f || a <= 0.0f) {
        return;
    }
    const f32 fill = std::clamp(fill_fraction, 0.0f, 1.0f);
    if (fill <= 0.0f) {
        return;
    }

    constexpr u32 kSegments = 24u;
    const f32 start_angle = -kPi * 0.5f;
    const f32 sweep = 2.0f * kPi * fill;
    const usize first_vert = impl_->pending_ui_tris.size();
    for (u32 segment_index = 0u; segment_index < kSegments; ++segment_index) {
        const f32 angle0 = start_angle + sweep * (static_cast<f32>(segment_index) / static_cast<f32>(kSegments));
        const f32 angle1 = start_angle + sweep * (static_cast<f32>(segment_index + 1u) / static_cast<f32>(kSegments));
        impl_->pending_ui_tris.push_back(TextVertex{cx, cy, 0.5f, 0.5f, r, g, b, a});
        impl_->pending_ui_tris.push_back(TextVertex{cx + std::cos(angle0) * radius, cy + std::sin(angle0) * radius, 0.0f, 0.0f, r, g, b, a});
        impl_->pending_ui_tris.push_back(TextVertex{cx + std::cos(angle1) * radius, cy + std::sin(angle1) * radius, 0.0f, 0.0f, r, g, b, a});
    }
    const usize added = impl_->pending_ui_tris.size() - first_vert;
    if (added > 0u) {
        impl_->pending_hud_cmds.push_back(HudCmd{HudCmd::Kind::Triangles, impl_->pending_ui_tri_batches.size()});
        impl_->pending_ui_tri_batches.push_back(UiTriBatch{first_vert, added});
        impl_->frame_finalized = false;
    }
}

void Dx11Renderer::draw_text_screen(f32 x_px,
                                    f32 y_px,
                                    f32 scale,
                                    f32 r,
                                    f32 g,
                                    f32 b,
                                    f32 a,
                                    std::string_view text) {
    if (!is_initialized() || text.empty() ||
        !std::isfinite(x_px) || !std::isfinite(y_px) || !std::isfinite(scale) ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
        return;
    }
    TextDraw td{};
    td.x = x_px;
    td.y = y_px;
    td.scale = scale;
    td.r = r;
    td.g = g;
    td.b = b;
    td.a = a;
    td.text.assign(text.data(), text.size());
    impl_->pending_hud_cmds.push_back(HudCmd{HudCmd::Kind::Text, impl_->pending_texts.size()});
    impl_->pending_texts.push_back(std::move(td));
    impl_->frame_finalized = false;
}

void Dx11Renderer::measure_text_px(std::string_view text,
                                   f32 scale,
                                   f32& out_w,
                                   f32& out_h) const {
    if (!is_initialized() || text.empty() || !std::isfinite(scale)) {
        out_w = 0.0f;
        out_h = 0.0f;
        return;
    }
    detail::measure_text(impl_->font_atlas, text, scale, out_w, out_h);
}

#else  // !GEAI_PLATFORM_WINDOWS

// ============================================================================
// Non-Windows 2D & HUD Stubs
// ============================================================================

void Dx11Renderer::draw_2d_scene(const Camera2D& /*cam*/,
                                 const Quad2D* /*quads*/,
                                 u32 /*quad_count*/,
                                 const PointLight2D* /*lights*/,
                                 u32 /*light_count*/,
                                 f32 /*ambient_intensity*/,
                                 const DebugBox2D* /*debug_boxes*/,
                                 u32 /*debug_count*/,
                                 const Occluder2D* /*occluders*/,
                                 u32 /*occluder_count*/) {}

void Dx11Renderer::draw_2d_line(const Camera2D& /*cam*/,
                                f32 /*x0*/,
                                f32 /*y0*/,
                                f32 /*x1*/,
                                f32 /*y1*/,
                                f32 /*r*/,
                                f32 /*g*/,
                                f32 /*b_col*/) {}

void Dx11Renderer::draw_ui_rect_screen(f32 /*x_px*/,
                                       f32 /*y_px*/,
                                       f32 /*w_px*/,
                                       f32 /*h_px*/,
                                       f32 /*r*/,
                                       f32 /*g*/,
                                       f32 /*b*/,
                                       f32 /*a*/) {}

void Dx11Renderer::draw_ui_image_screen(f32 /*x*/,
                                        f32 /*y*/,
                                        f32 /*w*/,
                                        f32 /*h*/,
                                        u32 /*texture_id*/,
                                        f32 /*u0*/,
                                        f32 /*v0*/,
                                        f32 /*u1*/,
                                        f32 /*v1*/,
                                        f32 /*r*/,
                                        f32 /*g*/,
                                        f32 /*b*/,
                                        f32 /*a*/) {}

void Dx11Renderer::draw_ui_rounded_rect_screen(f32 /*x*/,
                                               f32 /*y*/,
                                               f32 /*w*/,
                                               f32 /*h*/,
                                               f32 /*radius*/,
                                               f32 /*r*/,
                                               f32 /*g*/,
                                               f32 /*b*/,
                                               f32 /*a*/,
                                               f32 /*border_thickness*/,
                                               f32 /*br*/,
                                               f32 /*bg*/,
                                               f32 /*bb*/,
                                               f32 /*ba*/) {}

void Dx11Renderer::draw_ui_circle_screen(f32 /*cx*/,
                                         f32 /*cy*/,
                                         f32 /*radius*/,
                                         f32 /*r*/,
                                         f32 /*g*/,
                                         f32 /*b*/,
                                         f32 /*a*/,
                                         f32 /*fill_fraction*/) {}

void Dx11Renderer::draw_text_screen(f32 /*x_px*/,
                                    f32 /*y_px*/,
                                    f32 /*scale*/,
                                    f32 /*r*/,
                                    f32 /*g*/,
                                    f32 /*b*/,
                                    f32 /*a*/,
                                    std::string_view /*text*/) {}

void Dx11Renderer::measure_text_px(std::string_view /*text*/,
                                   f32 /*scale*/,
                                   f32& out_w,
                                   f32& out_h) const {
    out_w = 0.0f;
    out_h = 0.0f;
}

#endif  // GEAI_PLATFORM_WINDOWS

}  // namespace geai::gpu
