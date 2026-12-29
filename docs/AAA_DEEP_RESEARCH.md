# Virtual Engine — Deep AAA Research & Honest Engine Audit (Historical v5.0 → v6.0 Blueprint)

> **Historical Snapshot (v5.0.0):** This audit reflects the v5.0.0 state (76 headers, 98 CTests). Many items listed below (GPU skinning, SSAO/color grading, `.gpak` VFS, `destroy_texture`, 3D audio/reverb, glTF 2.0 PBR/skin/anim, `asset-cook-3d`, `playtest-bot`, decals, Gerstner water, 64 point lights + 16 spot lights, 2-level HDR bloom) have since shipped in v6.0–v10.0.1 (**ABI v5.0**, 77 headers, 83 callbacks). See [CHANGELOG.md](../CHANGELOG.md) and [AI_CONTEXT.md](../AI_CONTEXT.md) for current status.

> **Purpose:** Brutally honest technical audit of Virtual Engine v5.0.0 (76 headers, 98 CTests) compared against modern AAA engines (Unreal Engine 5, Frostbite, id Tech, Decima) and autonomous AI-agent AAA game production pipelines. **Research & planning document — no code modified in this step.**

---

## 1. Honest Internal Wiring Audit (76 Engine Headers)

Having a C++20 header with unit tests is **Phase 1**. Wiring it into the **DirectX 11 GPU, WASAPI Audio, `.gpak` VFS, Host ABI (`module_api.h`), and Showcase Games** so an AI agent can actually ship a AAA game with it is **Phase 2**.

| Bucket | Count | Reality |
|---|---:|---|
| **1. Fully Wired End-to-End** | **12** | Core + GPU/Audio/Platform + Host ABI + CLI + Showcase Games (`module_api.h`, `module_host.hpp`, `conflict_checker.hpp`, `gpu_renderer.hpp`, `audio.hpp`, `audio_output.hpp`, `window.hpp`, `memory.hpp`, `types.hpp`, `image.hpp`, `picture.hpp`, `style.hpp`). |
| **2. Partially Wired** | **27** | Exists in DX11/CLI/Studio, but missing Host ABI exposure, runtime VFS, or full asset pipeline (`gltf.hpp`, `wav_loader.hpp`, `pak_archive.hpp`, `scene.hpp`, `input_map.hpp`, `materials_assets.hpp`, `ui.hpp`, `jobs.hpp`, etc.). |
| **3. Header-Only (CPU Libraries)** | **37** | Tested C++20 headers usable via `#include` inside DLLs, but zero GPU/Audio/Host-ABI runtime bridge (`skeleton.hpp`, `navmesh_3d.hpp`, `ai_tactical.hpp`, `world_streaming.hpp`, `render_graph.hpp`, `audio_3d.hpp`, `audio_dsp.hpp`, `ui_layout.hpp`, `terrain.hpp`, `atmosphere.hpp`, `vehicle.hpp`, `destruction_acoustics.hpp`, `reflection.hpp`, `prefab.hpp`, `resource_cache.hpp`, etc.). |

### Immediate High-Leverage "Already Built, Just Unwired" Gaps
1. **DX11 GPU Skinning (`draw_3d_mesh_skinned`)** exists in `dx11_renderer.cpp`, but has **no** `emit_mesh_3d_skinned` in `module_api.h` / `host_bridge.cpp`.
2. **DX11 SSAO & Cinematic Color Grading (`PostProcessConfig`)** and **`ShadowConfig3D`** exist in `dx11_renderer.cpp`, but are **not exposed** in `GeaiPostProcess` / `module_api.h`.
3. **DX11 `draw_3d_debug_box` & `destroy_texture`** exist in `dx11_renderer.cpp`, but are **not exposed** in `module_api.h` (module textures cannot be freed mid-game).
4. **`.gpak` Archive (`pak_archive.hpp`)** is write-only in `cmd_package` — `host_bridge.cpp` does **not** mount `assets.gpak` as a Virtual File System (VFS) for `load_texture_png` / `load_mesh_glb` / `load_wav_clip`.
5. **Live 3D Audio & DSP (`audio_3d.hpp`, `audio_dsp.hpp`, `wav_loader.hpp`)** — `play_wav_clip` lacks pitch/loop/3D position/voice-stop; `audio_dsp.hpp` (Reverb/Delay/Biquad) is not wired into live WASAPI output; `cb_emit_sfx` ignores `pitch`.
6. **Runtime `scene.hpp` & `input_map.hpp`** — currently offline CLI validators only; `cmd_runtime.cpp` still uses hardcoded keyboard-to-button mapping.

---

## 2. True AAA Capabilities Still Missing (External Web Research)

### A. AAA Rendering & Lighting (DX11 / Compute 5.0)
| Priority | Missing AAA Feature | Why It Matters for AAA Visuals | Implementation Path in Virtual Engine |
|---|---|---|---|
| **P0** | **IBL (Environment Cubemap + BRDF LUT)** | Metallic & smooth PBR surfaces look flat/plastic without sky/environment reflections. | Procedural sky-to-cubemap irradiance + split-sum BRDF LUT (`Texture2D`) sampled in `kMesh3DPS`. |
| **P0** | **Cascaded Shadow Maps (CSM — 3 Cascades)** | Single `1024²` shadow map blurs on large open worlds; CSM gives razor-sharp near shadows + 200m+ far shadows. | `Texture2DArray` (3 slices) + frustum split distances + smooth cascade blending in `kMesh3DPS`. |
| **P0** | **Full glTF 2.0 PBR + Skeleton + Animation Importer** | Real AAA 3D assets (Blender/Meshy/Tripo/Sketchfab) come as `.glb` with embedded albedo/normal/ORM textures, rigs, and animations. | Extend `gltf.hpp` to decode embedded PNG/JPEG images, PBR material factors, `skins` (inverseBindMatrices + JOINTS_0/WEIGHTS_0), and `animations` channels. |
| **P1** | **Clustered / Tiled Forward+ Lighting (256+ Lights)** | Currently capped at `kMaxPointLights3D = 8`. AAA interiors/cities need 128–512 dynamic lights. | DX11 DirectCompute 5.0 light-culling shader + `StructuredBuffer<GpuPointLight3D>` + tile/cluster index list. |
| **P1** | **Projected 3D Decals** | Bullet holes, scorch marks, tire tracks, cracks on any surface without modifying geometry. | Box-projected depth-reconstructed decal pass (`draw_3d_decals`) using existing `depth_srv`. |
| **P1** | **AAA Water Shader** | Open-world lakes/oceans need animated Gerstner waves, depth-based absorption/foam, and Fresnel reflections. | Dedicated `kWaterVS`/`kWaterPS` sampling `depth_srv` + procedural sky reflection. |
| **P2** | **SSR (Screen-Space Reflections) & Volumetric Fog** | Wet streets, puddles, and volumetric god-rays through shadow maps. | Screen-space depth ray-march pass + froxel volumetric light scattering. |
| **P2** | **TAA (Temporal Anti-Aliasing)** | Eliminates specular/foliage shimmering better than FXAA alone. | Halton sub-pixel camera jitter + motion vector buffer + history color clamping. |

### B. AAA Character Animation & Physics
| Priority | Missing AAA Feature | Why It Matters | Implementation Path |
|---|---|---|---|
| **P0** | **2D Blend Spaces & Root Motion Extraction** | Smooth walk/jog/sprint/strafe transitions with zero foot-skating. | Extend `skeleton.hpp` with `BlendSpace2D` (barycentric triangle blending) + `extract_root_motion_delta()`. |
| **P1** | **Motion Matching** | Modern AAA locomotion standard (no hand-authored 50-state FSM spaghetti). | `motion_matching.hpp`: pose/trajectory feature database + KD-tree/linear nearest-pose search + inertial blending. |
| **P1** | **Morph Targets / Facial Blendshapes** | Facial expressions, muscle flexing, and dialogue lip-sync. | Per-vertex delta arrays blended in VS/CPU (`blendshape_weights[8]`) + audio-amplitude viseme driver. |
| **P1** | **Active Ragdoll & Joint Limits (Hinge / Cone-Twist)** | Realistic hit reactions, knockdowns, and physical-to-animation get-up recovery. | Extend `character_joints.hpp` with angular cone-twist/hinge constraints + PD joint motors. |

### C. AAA AI-Agent Production Pipeline (Autonomous AAA Production)
| Priority | Missing Capability | Why It Matters for Autonomous AI Agents | Implementation Path |
|---|---|---|---|
| **P0** | **ABI v4.3 "Full-Power" Host Bridge** | Lets AI-written gameplay DLLs invoke GPU skinning, SSAO/color grading, CSM, decals, 3D audio, DSP reverb, `.gpak` VFS, and `destroy_texture` cleanly. | Append-only ABI v4.3 callbacks in `module_api.h` + `host_bridge.cpp`. |
| **P0** | **Automated glTF Asset Cooker (`asset-cook-3d`)** | AI agents downloading/generating `.glb` models need auto-normalization (unit scale, Y-up, bounding box, LOD generation, collision hull, texture extraction). | `geai_agent asset-cook-3d <in.glb> --out <dir>` producing ready-to-load mesh + material + LODs + manifest. |
| **P1** | **Autonomous Playtest Bot Personas (`playtest-bot`)** | Verifies gameplay fun, balance, soft-locks, FPS dips, and NavMesh reachability without human QA. | `geai_agent playtest-bot <dll> --persona explorer|speedrunner|combat --ticks 3600` outputting telemetry + heatmap + soft-lock receipt. |
| **P1** | **Interactive Music Stem Mixer & Cutscene Sequencer Runtime** | Dynamic combat/stealth/exploration music stems + multi-camera cinematic cutscenes. | Wire `sequencer_qa.hpp` + multi-stem `audio_dsp.hpp` into `host_bridge.cpp`. |
| **P2** | **Cross-Platform Vulkan/Metal GPU Backend + Live Scene Inspector** | Enables Linux/macOS headless AAA rendering & visual editor inspection. | Implement `IRenderBackend` (`platform_hal.hpp`) on Vulkan/Metal. |

---

## 3. Recommended Execution Order (When User Approves)

- **Phase A (The "Wiring & GlTF" Multiplier — Highest Immediate ROI):**
  1. ABI v4.3 Host Bridge (expose GPU skinning, SSAO/color grading, Shadow config, 3D debug boxes, `destroy_texture`, 3D spatial WAV + pitch/loop, live WASAPI `audio_dsp` reverb/EQ, `.gpak` VFS reader).
  2. Full glTF 2.0 `.glb` Importer (embedded PBR textures + materials + skeletons + animations) + `geai_agent asset-cook-3d`.
- **Phase B (True AAA Visual Leap — DX11):**
  3. Procedural IBL + BRDF LUT in `kMesh3DPS`.
  4. 3-Cascade Shadow Maps (`Texture2DArray` CSM).
  5. DirectCompute 5.0 Clustered/Tiled Lighting (256+ 3D point lights).
  6. Projected 3D Decals + AAA Water Shader.
- **Phase C (AAA Character & Autonomous AI QA):**
  7. `BlendSpace2D` + Root Motion + Motion Matching + Morph Targets + Active Ragdoll Limits.
  8. `geai_agent playtest-bot` (explorer/combat/speedrunner personas + soft-lock & balance report).
  9. Next-Gen AAA Showcase Game (animated skeletal character + glTF PBR props + IBL + CSM + Water + Decals + 3D Reverb Audio!).
