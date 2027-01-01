# AGENTS.md — CLI-First Agent Contract (v11.0.0 / ABI v5.6)

Operational manual for **any** AI coding agent (Claude Code, Gemini CLI, Antigravity, Cursor, Codex, Aider) working in `GameEngineForAI` (**Virtual Engine v11.0.0 / ABI v5.6**).

> **ZERO MCP required. ZERO extra API keys required.** Every verification, build, headless render, and multi-agent conflict check runs locally via standard CLI tools.
> See [.agents/skills/virtual-engine/SKILL.md](.agents/skills/virtual-engine/SKILL.md) for the bundled Antigravity skill workflow.

---

## 1. Strict Engineering Rules

- **Standard**: C++20, MSVC `/W4 /WX /permissive- /fp:precise`.
- **Quality bar**: **ZERO** warnings, **ZERO** memory leaks, **ZERO** third-party dependencies.
- **Reuse existing engine headers** under `engine/include/geai/`:
  - `types.hpp`, `memory.hpp`, `jobs.hpp`, `ecs.hpp`, `physics.hpp`, `physics3d.hpp`, `particles.hpp`, `nav.hpp`, `procgen.hpp`, `anim.hpp`, `ui.hpp`, `save.hpp`, `net.hpp`, `sprite_atlas.hpp`, `json.hpp`, `image.hpp`, `observer.hpp`, `audio.hpp`, `audio_output.hpp`, `blueprint.hpp`, `game.hpp`, `game_view.hpp`, `playtest.hpp`, `engine_api.h`, `module_api.h`, `module_host.hpp`, `gpu_renderer.hpp`, `conflict_checker.hpp`, `picture.hpp`, `window.hpp`, `trace_export.hpp`, `level_3d.hpp`, `procedural_mesh_3d.hpp`, `vfx_lab.hpp`, `material_lab.hpp`, `postfx_lab.hpp`.
- **Look-Dev First Rule**: When authoring particles, materials, or post-FX, iterate and visually verify them in the isolated Visual Labs (`vfx-preview`, `mat-preview`, `fx-preview` with `--audit-visual`) before wiring them into gameplay DLLs.
- **Namespace & style**: All engine symbols live in `geai::` (C ABI in `engine_api.h` and `module_api.h` uses `extern "C"`).
- **Minimal edits**: Only touch files explicitly assigned to your task. Never edit `CMakeLists.txt` or core headers unless your task owns them.

---

## 2. v11.0.0 Hybrid Architecture (Multi-DLL Orchestrator + DX11 2D/3D, ABI v5.6)

GameEngineForAI combines four layers so 15–40 parallel agents can build rich 2D/2.5D/3D games rapidly and safely:

| Layer | Component | Responsibility |
|---|---|---|
| **Core** | `geai_core` | Bare-metal C++20 engine: `LinearArena` / pool allocators, SoA ECS with `memcpy` snapshots, deterministic 2D physics, strict JSON / RFC 6902 patch, procedural 2D spatial audio synthesizer & WAV writer, semantic observer, CPU renderer, `MemoryTracker`, Chrome Trace exporter (`trace_export.hpp`). |
| **Gameplay DLLs (ABI v5.6)** | `module_api.h` + `module_host.hpp` | Hot-reloadable C++20 gameplay modules (`GEAI_MODULE_API_VERSION == 5u`, `GEAI_MODULE_ABI_MINOR == 6u`, `struct_size` + `abi_minor` + `GEAI_HOST_HAS` guards) orchestrated by `MultiModuleOrchestrator`. Isolated `LinearArena` persistent state slices, deterministic cross-DLL topological `(phase, name)` scheduling, per-tick deterministic Event Bus (`GeaiEvent`, `publish_event`/`poll_events`), full `save_all_snapshots`/`restore_all_snapshots` rollback, SEH crash guard, structured `get_last_error` diagnostics, and `compute_parallel_batches()`. |
| **GPU Renderer** | `gpu_renderer.hpp` | DirectX 11 hardware renderer: 2D/2.5D dynamic point lights & 2D shadows, additive/alpha blending (`GeaiBlendMode`), textured quads (1024-slot `pixel_art`-aware deduplicated texture cache), 3D PBR v2/v3 mesh pipeline with hemisphere sky/horizon/ground IBL + Fresnel specular sky reflection (`kMesh3DPS`, driven by `Skybox3D` or neutral studio sky defaults) and true inverted-hull back-face toon outline pass (`D3D11_CULL_FRONT` + normal extrusion + customizable ink color when `GEAI_SHADING_TOON` & `outline_width > 0`), multi-viewport `set_viewport_3d`, `set_camera_3d`, `camera_is_aabb_visible_3d`, `camera_spring_arm_3d`, `world_to_screen_3d`, `emit_mesh_3d`, `emit_mesh_3d_instanced`, `emit_mesh_3d_pbr`, `emit_mesh_3d_pbr_v2`, `emit_mesh_3d_pbr_v3`, `emit_mesh_3d_skinned`, `emit_mesh_3d_skinned_pbr_v2`, `emit_billboard_3d`, `emit_billboard_3d_ex`, `emit_decal_3d`, `emit_decal_3d_ex`, `emit_trail_3d`, `emit_water_3d`, `emit_light_3d`, `emit_spot_light_3d`, `set_directional_light_3d`, `set_time_of_day_3d` (`GeaiTimeOfDay3D` / `GeaiAtmosphereOut3D`), `Skybox3D`, `Fog3D`, **3-Cascade Directional Shadow Map Atlas (`3072×1024`, `ShadowConfig3D::cascade_count`, texel-snapped nested cascades with per-tile 3×3 PCF)** + **1024×1024 Primary Spot-Light Shadow Map** (3×3 PCF) + instanced shadow casters, mipmaps + 16× anisotropic filtering, back-to-front alpha sort, GPU timing, OBJ & glTF 2.0/GLB loaders, 3-wave horizontal Gerstner water (Schlick Fresnel sky reflection, sun specular glint, backlit crest glow, animated wave-crest foam), height+exponential atmospheric fog, `ddx`/`ddy` normal-reconstructed SSAO, 2-level multi-mip HDR Bloom pyramid + Contrast Adaptive Sharpening (CAS, `PostProcessConfig::sharpen_strength`, `set_post_process_sharpen`) + **`set_post_process_v3` (`GeaiPostProcessV3`: AgX / ACES / Neutral `GeaiTonemapMode`, 8-tap bokeh Depth-of-Field, 12-tap radial Volumetric Sun Shafts)** + **`set_post_process_v4` (`GeaiPostProcessV4`: Screen-Space Reflections (SSR), 1024×1024 Primary Spot-Light Shadow Map, customizable Toon Outline Ink Color)** + color grading + custom HLSL shaders, styled HUD text & rounded/textured UI (`measure_text`, `emit_text_ex`, `emit_ui_image`, `emit_ui_rounded_rect`, `emit_ui_circle`) + immediate UI widgets, and **headless PNG frame/strip/SoM/1×3 multi-cam capture**. |
| **Conflict Checker** | `geai_agent verify-conflicts` | Static DAG validator over `*.manifest.json` files: catches file ownership collisions, write-write/read-write hazards, dependency cycles, missing owned files (`--check-files`), event publisher/subscriber edges, and Mermaid DAG export (`--mermaid`). |

Supporting libraries:
- `geai_platform` — Win32 window, full 256-key/raw-mouse input, XInput `Gamepad`, WASAPI `AudioOutput`, WIC `load_picture`, 60 Hz `FramePacer`.
- `geai_ai` — Optional WinHTTP LLM client & director (not required for CLI-first agent workflows).
- `geai_studio_lib` — Interactive play screen, level editor (F4), and `geai_studio` CLI commands.

### ABI v5.6 Host Callbacks (`GeaiHostContext` — 166 Nullable Function Pointers)

All callbacks are nullable and must be null-checked by modules before invocation:
- **2D / HUD / Immediate UI**: `set_camera_2d`, `emit_quad` (supports `texture_id`, UVs, `GEAI_BLEND_ALPHA` / `GEAI_BLEND_ADDITIVE`), `emit_light`, `emit_occluder_2d`, `emit_debug_box`, `emit_line_2d`, `emit_text`, `measure_text`, `emit_text_ex` (`GeaiTextStyle`: left/center/right alignment, 8-way outline, drop shadow), `emit_ui_rect`, `emit_ui_image` (textured HUD layer), `emit_ui_rounded_rect`, `emit_ui_circle` (progress arcs/rings), `ui_button`, `ui_slider`, `log_msg`.
- **3D / PBR v2–v3 / Instancing / Skinning / Post-FX v3–v4 / Atmosphere / Camera Rig / Multi-Viewport / Gizmos / Picking**: `set_viewport_3d(x, y, w, h)` (`0,0,0,0` resets to full framebuffer), `set_camera_3d` (`GeaiCamera3D`), `camera_screen_to_ray_3d`, `camera_is_aabb_visible_3d` (6-plane frustum culling), `camera_spring_arm_3d` (TPS wall-avoidance camera probe), `camera_rig_3d_create`, `camera_rig_3d_update` (spring-damper follow/orbit, roll tilt, auto camera sync), `camera_rig_3d_add_trauma` (quadratic shake + FOV kick), `camera_rig_3d_destroy`, `world_to_screen_3d` (3D→2D HUD projection), `emit_mesh_3d` (`GeaiMesh3DInstance`: `GEAI_MESH_CUBE=0`, `PLANE=1`, `SPHERE=2`, `CYLINDER=3`, `CONE=4`, `CAPSULE=5`, `TORUS=6`, `WEDGE=7`), `emit_mesh_3d_instanced` (GPU instanced rendering + instanced shadow casters), `emit_mesh_3d_pbr` (`GeaiMesh3DPbrInstance`), `emit_mesh_3d_pbr_v2` (`GeaiMesh3DPbrV2Instance`: emissive map, `alpha_mode`, `alpha_cutoff`, `double_sided`), `emit_mesh_3d_pbr_v3` (`GeaiMesh3DMaterialExt`: `uv_scale`/`uv_offset` tiling, `GEAI_SHADING_PBR` / `GEAI_SHADING_TOON` cel-shading + inverted-hull outline / `GEAI_SHADING_UNLIT` / `GEAI_SHADING_FOLIAGE` (3: GPU vertex wind sway + sun-backlit subsurface translucency) / `GEAI_SHADING_TERRAIN_SPLAT` (4: height/slope triplanar rock, grass/soil, snow splatting)), `mesh_lod_group_create`, `emit_mesh_3d_lod` (Gribb-Hartmann frustum sphere cull + distance-hysteresis LOD selection), `mesh_lod_group_destroy`, `verlet_chain_3d_create`, `verlet_chain_3d_set_pin`, `verlet_chain_3d_step`, `verlet_chain_3d_destroy`, `emit_mesh_3d_skinned` (`GeaiSkinnedMesh3DInstance`), `emit_mesh_3d_skinned_pbr_v2` (`GeaiSkinnedMesh3DPbrV2Instance`), `emit_billboard_3d`, `emit_billboard_3d_ex` (roll rotation, sprite-sheet UV rect, soft edge fade), `emit_decal_3d`, `emit_decal_3d_ex` (oriented normal decals for walls/slopes/ceilings), `emit_trail_3d` (camera-facing 3D ribbon trails), `emit_water_3d`, `emit_light_3d`, `emit_spot_light_3d` (`GeaiSpotLight3D`, up to 16 Cook-Torrance GGX cone lights with smooth inner/outer falloff), `set_directional_light_3d` (standalone sun light independent of skybox), `set_time_of_day_3d` (`GeaiTimeOfDay3D` / `GeaiAtmosphereOut3D` — 24h solar arc + 7 weather presets auto-syncing `Skybox3D`, `DirectionalLight3D`, and `Fog3D`), `step_atmosphere_3d` (advances 24h clock, weather crossfades, wind gusts, lightning, and feeds wind params to foliage shaders), `set_skybox_3d`, `set_fog_3d`, `set_shadow_config_3d` (`ShadowConfig3D::cascade_count`, `3072×1024` 3-cascade CSM atlas), `set_post_process`, `set_post_process_v2`, `set_post_process_sharpen` (CAS), `set_post_process_v3` (`GeaiPostProcessV3`: **AgX / ACES / Neutral** `GeaiTonemapMode`, 8-tap bokeh Depth-of-Field, 12-tap radial Volumetric Sun Shafts), `set_post_process_v4` (`GeaiPostProcessV4`: **Screen-Space Reflections (SSR)**, **1024×1024 Primary Spot-Light Shadow Map** with 3×3 PCF, customizable **Toon Outline Ink Color**), `emit_debug_box_3d`, `emit_line_3d`, `emit_sphere_wire_3d`.
- **Terrain, Splines & IK (ABI v5.3–v5.5)**: `create_terrain_3d` (`GeaiTerrainConfig3D` -> returns `terrain_id` & `mesh_id`), `terrain_3d_sample_height` (bilinear height + surface normal), `spline_3d_create`, `spline_3d_sample` (Catmull-Rom position + unit tangent), `spline_3d_destroy`, `ik_solve_two_bone_3d` (`GeaiTwoBoneIkResult3D`), `ik_solve_fabrik_3d` (FABRIK multi-bone chain IK, up to 32 joints).
- **Persistent 3D Particle Emitters (ABI v5.4)**: `particle_3d_create_emitter`, `particle_3d_update_emitter`, `particle_3d_burst`, `particle_3d_step`, `particle_3d_destroy_emitter` (deterministic SoA/xorshift32 emitters supporting continuous emit rate, cone spread, gravity, color/size over lifetime, billboard particles, and spinning 3D mesh debris particles).
- **Assets, glTF 2.0 & `.gpak` VFS**: `create_texture_rgba8`, `load_texture_png` (1024-slot cap with `pixel_art`-aware deduplication cache), `destroy_texture`, `load_mesh_obj`, `create_mesh_3d`, `update_mesh_3d` (dynamic vertex/index updates), `create_skinned_mesh_3d`, `load_mesh_glb`, `load_glb_scene` (`GeaiGlbSceneInfo`), `sample_glb_animation`, `blend_glb_animations` (smooth bone-matrix crossfade with 3×3 orthonormalization), `mount_pak`.
- **Input, Window Control & Sandboxed Save/Load**: `input_state` (`GeaiInputState`: 256-key `keys`/`keys_pressed`, raw `mouse_dx`/`mouse_dy`, gamepad analogs/triggers, `text_utf32`), `window_info` (`GeaiWindowInfo`: framebuffer size, fullscreen, cursor lock, vsync, `render_alpha`), `set_cursor_locked`, `set_window_title`, `set_fullscreen`, `set_vsync`, `request_quit`, `load_input_map`, `is_action_down`, atomic `save_write` / `save_read`.
- **3D Physics, Rigid-Body Dynamics, Vehicles, Terrain Collider, Character Controller & NavMesh (ABI v4.6–v5.5)**: OBB-aware 15-axis SAT rotated box collision, `physics_3d_clear`, `physics_3d_add_box`, `physics_3d_add_dynamic_box`, `physics_3d_add_sphere`, `physics_3d_add_capsule`, `physics_3d_remove_body`, `physics_3d_step`, `physics_3d_set_terrain` (binds `create_terrain_3d` heightmap as live collider with bilinear height/normal bounce & friction), `physics_3d_set_body_flags` (`is_kinematic`, `enable_ccd`, per-body `gravity_scale`), `physics_3d_get_body_pos`, `physics_3d_set_body_pos`, `physics_3d_get_body_vel`, `physics_3d_set_body_vel`, `physics_3d_get_body_rot`, `physics_3d_set_body_rot`, `physics_3d_get_body_ang_vel`, `physics_3d_set_body_ang_vel`, `physics_3d_add_force`, `physics_3d_add_torque`, `physics_3d_apply_impulse_at_point`, `physics_3d_set_body_sleeping`, `physics_3d_is_body_sleeping`, `physics_3d_set_body_material` (friction/restitution), `physics_3d_set_body_filter` (`layer_mask`/`collide_mask`/`is_trigger`), `physics_3d_add_joint` / `physics_3d_remove_joint` (Distance & Spring joints), `physics_3d_add_joint_ex` (`GeaiPhysicsJoint3DEx`: **Fixed**, **Hinge** with axis/limits/motor, **Slider** prismatic rail with limits/motor), `physics_3d_debug_draw` (1-call collider/joint/contact wireframe overlay), `physics_3d_poll_contacts` (`GeaiPhysicsContact3D`), `physics_3d_raycast` (`GeaiRaycastHit3D`), `physics_3d_raycast_all`, `physics_3d_sphere_overlap`, `physics_3d_sphere_cast`, `vehicle_3d_create`, `vehicle_3d_step` (4-wheel raycast vehicle physics with native terrain heightmap integration), `vehicle_3d_get_state`, `vehicle_3d_destroy`, `character_3d_move_and_slide` (`GeaiCharMoveResult3D`: deterministic gravity, wall-sliding, ceiling stop, auto step-up), `nav_3d_clear`, `nav_3d_add_poly`, `nav_3d_find_path`.
- **Audio (Multi-Bus WAV Voices, Foley SFX, Bus DSP & 3D Reverb Zones)**: `emit_sfx`, `emit_sfx_spatial`, `emit_sfx_material_3d` (`GEAI_MAT_SFX_WOOD/GLASS/METAL/STONE/BOUNCE/SPLASH`), `set_music_state`, `load_wav_clip`, `play_wav_clip`, `play_wav_clip_ex`, `play_wav_clip_3d`, `play_wav_voice`, `stop_wav_voice`, `update_wav_voice_3d`, `update_wav_voice_3d_ex` (Doppler pitch shift + occlusion attenuation), `set_audio_bus_volume`, `audio_set_bus_lowpass` (independent per-bus Biquad low-pass filter on SFX (1), Music (2), and Ambient (3) before Master (0) mix), `set_audio_listener_3d`, `set_audio_reverb`, `audio_3d_add_reverb_zone`, `audio_3d_clear_reverb_zones`.
- **Networking & Rollback Netcode (ABI v5.6)**: `net_udp_bind`, `net_udp_send`, `net_udp_recv`, `net_udp_close` (non-blocking UDP peer transport), `net_rollback_create`, `net_rollback_submit_input`, `net_rollback_step`, `net_rollback_destroy` (deterministic rollback netcode).
- **Deterministic Event Bus, Telemetry, Diagnostics & Style (ABI v4.11 / v5.6)**: `publish_event(event_user, &GeaiEvent)` / `poll_events(event_user, &out_events)` (cleared each tick, capped at `MultiModuleOrchestrator::kMaxEventsPerTick = 1024`), `report_entity_meta` (`GeaiEntityMeta`), `art_style` (`GeaiArtStyle`), and `get_last_error` (ABI v4.10 structured error query). ABI v5.0–v5.6 adds `struct_size`, `abi_minor`, and `GEAI_HOST_HAS(ctx, field)` header guards. Declare `events_published` / `events_subscribed` in `GeaiSystemManifest` and `*.manifest.json`.

---

## 3. Build & Test Commands

```powershell
# Configure & build (Debug, strict /W4 /WX /permissive- /fp:precise)
cmake --preset debug
cmake --build --preset debug

# Run unit tests
ctest --preset debug --output-on-failure

# Release / Release AVX2 / Debug ASan presets
cmake --preset release
cmake --build --preset release
cmake --preset debug-asan
cmake --build --preset debug-asan

# Optional: add built CLI tools to Windows user PATH
.\tools\install.ps1
```

---

## 4. CLI Reference

### 4.1 `geai_agent` (v11.0.0 / ABI v5.6 Agent, Vision-QA & Swarm Gatekeeper — 41 Commands)

| Command | Purpose |
|---|---|
| `geai_agent capabilities` | Print compact JSON listing version `11.0.0` / ABI `5.6`, all 41 CLI commands, all 166 ABI v5.6 callbacks, style presets, asset generators, templates, and anti-slop gates. |
| `geai_agent daemon` | Run a persistent zero-cold-start JSON-RPC session (`ping`, `capabilities`, `exec`, `session_open`, `session_step`, `session_inspect`, `session_screenshot`, `session_snapshot_save`, `session_snapshot_restore`, `session_close`, `quit`). |
| `geai_agent style-init <out.style.json> [--preset <name>]` | Create a user-editable art direction & anti-slop QA contract (`tactical_clean`, `pixel_art`, `noir`, `cozy_pastel`, `retro_crt`, `cyberpunk`, `custom`). |
| `geai_agent new-game <dir> --name <game> [--template topdown\|platformer\|fps3d\|racing3d] [--style <preset>] [--3d]` | Scaffold a complete non-slop multi-agent starter game with `style.json`, ABI v5.6 module, manifest, and `smoke.scenario.json`. |
| `geai_agent build-game <dir>` | One-command build wrapper for scaffolded game modules with automatic MSVC `vcvars64.bat` detection. |
| `geai_agent asset-gen <out.png> [--kind hd_hero\|hd_enemy\|hd_orb\|hd_tile\|hd_crate\|brick\|metal\|wood\|grass\|water\|grid\|hero_sheet\|enemy_sheet] [--vector-json <recipe.json>] [--size N] [--style <preset\|file>]` | Generate deterministic 4× SSAA HD vector sprites or procedural textures driven by `style.json`. |
| `geai_agent asset-gen-3d <out.glb> [--kind <kind>] [--mesh-json <recipe.json> --preview-out <turntable.png> --size N]` | Generate deterministic procedural 3D `.glb` mesh assets (or declarative recipe meshes via `procedural_mesh_3d.hpp`) with optional turntable PNG preview. |
| `geai_agent sfx-gen <out.wav> [--kind <kind>] [--duration S]` | Synthesize deterministic procedural `.wav` sound effects. |
| `geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]` | Process external PNG sprites: auto corner background removal, tight alpha crop, and bilinear/nearest resize. |
| `geai_agent asset-cook-3d <in.glb> --out <dir>` | Inspect and cook external 3D `.glb` assets (PBR materials, skinning, animations). |
| `geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]` | Validate asset manifest files on disk (PNG decode/dimensions, OBJ integrity/vertex caps, material JSON). |
| `geai_agent package <dll_path> --out <dir> [--assets <dir>] [--name <game_name>]` | Bundle a gameplay DLL, host runner, `assets.gpak` archive, and `play.bat` into a standalone playable folder. |
| `geai_agent audit-visual <image.png> [--frames N] [--style <preset\|file>]` | Deterministic anti-slop visual QA auditor (`BLACK_SCREEN`, `LOW_COLOR_VARIETY`, `MONOCHROME_SLOP`, `LOW_CONTRAST`, `LOW_DETAIL_PRIMITIVES`, `FROZEN_FRAMES`, 0–100 score). |
| `geai_agent scene-validate <scene.json>` / `scene-patch <scene.json> <patch.json> [--out <out.json>]` | Validate UUID scene graph DAGs and apply atomic RFC 6902 JSON patches with cycle & schema rejection. |
| `geai_agent input-validate <input_map.json>` / `level-validate <level.json>` | Validate declarative input action maps and tilemap levels (4-bit autotile + BFS spawn-to-goal reachability). |
| `geai_agent level3d-validate <level3d.json>` / `level3d-preview <level3d.json> --out <png>` / `level3d-patch <level3d.json> <patch.json> [--out <out.json>]` | Validate, render headless previews of, and apply RFC 6902 JSON patches to declarative 3D levels (`geai/level_3d.hpp`). |
| `geai_agent vfx-init <out.vfx.json> [--preset <name>]` / `vfx-validate <file.vfx.json>` / `vfx-preview <file.vfx.json> --out <strip.png> [--frames N] [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset\|file>]` | Isolated Particle/VFX Lab (`geai/vfx_lab.hpp`, shared `lookdev_stage.hpp`): author & validate declarative multi-layer `*.vfx.json` recipes (`fire`, `explosion`, `magic_portal`, `sparks`, `smoke`), render headless DX11 timeline contact strips with live dynamic glow, and convert 1-to-1 to ABI v5.6 `GeaiParticleEmitter3DDesc` via `to_abi_emitter_desc`. |
| `geai_agent mat-init <out.mat.json> [--preset <name>]` / `mat-validate <file.mat.json>` / `mat-preview <file.mat.json> --out <strip.png> [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset\|file>]` | Isolated Material/PBR Shaderball Lab (`geai/material_lab.hpp`, shared `lookdev_stage.hpp`): author & validate declarative `*.mat.json` recipes (`brushed_steel`, `obsidian_stone`, `neon_emissive`, `toon_hero`, `gold_alloy`, `matte_wood`) with procedural patterns (`checker`, `brushed`, `stone`, `wood`, `grid`), `pbr`/`toon`/`unlit` modes, and 3-panel (`SHADERBALL`, `LIGHT ROTATED`, `MULTI-SHAPE`) DX11 preview strips. |
| `geai_agent fx-init <out.fx.json> [--preset <name>]` / `fx-validate <file.fx.json>` / `fx-preview <file.fx.json> --out <strip.png> [--width W] [--height H] [--backdrop <name>] [--audit-visual] [--style <preset\|file>]` | Isolated Post-FX/Shader Lab (`geai/postfx_lab.hpp`, shared `lookdev_stage.hpp`): author & validate declarative `*.fx.json` recipes (`cinematic_agx`, `cyberpunk_bloom`, `noir_contrast`, `retro_warm`, `clean_tactical`) with `aces`/`agx`/`neutral` tonemapping, bloom, SSAO, DoF, SSR, optional `custom_hlsl` (`ps_5_0`), and 2-panel `BEFORE / AFTER` DX11 preview strips. |
| `geai_agent test-scenario <dll> <scenario.json>` | Run scripted input playtest scenarios (`keys`, `mouse_x/y`, `lmb`/`rmb`) and enforce draw/light/SFX/anomaly (`anomaly_details`)/determinism assertions. |
| `geai_agent playtest-bot <dll> --persona <explorer\|combat\|speedrunner> --ticks N [--visual-audit] [--out heatmap.json]` | Run an autonomous persona-driven QA bot against a gameplay DLL (optional `--visual-audit` anti-slop gate and `--out heatmap.json` coverage heatmap export). |
| `geai_agent qa-gate <dll> --manifests <dir> --scenario <file.json> [--style <preset\|file>] [--repo-root <dir>]` | All-in-one master gatekeeper combining conflict DAG + determinism + scenario assertions + structured `anomaly_details` + visual anti-slop audit. |
| `geai_agent verify-conflicts <manifest_dir> [--check-files] [--repo-root <dir>] [--mermaid]` | Validate all `*.manifest.json` files for disjoint `owned_files`, resolved `reads`/`writes` hazards, valid phases/components, acyclic `after` ordering, and event edges. `--check-files` verifies owned files exist on disk; `--mermaid` outputs a Mermaid `flowchart LR` DAG. Exits non-zero on conflict. |
| `geai_agent module-run <dll> [dll2 ...] [options]` | Load one or more ABI v5.6 gameplay DLLs via `MultiModuleOrchestrator`, step fixed ticks (reporting structured `anomaly_details`: `tick`, `callback`, `reason`), and capture a PNG contact strip (`--out strip.png`) or run live (`--window`). Options: `--ticks N`, `--frames K`, `--width W`, `--height H`, `--debug`, `--shader <file.hlsl>`, `--style <preset\|file>`, `--pak <assets.gpak>`, `--som`, `--som-json <file.json>`, `--multi-cam` (1×3: main, overhead, isometric), `--debug-view`, `--context-window`, `--verify-determinism`, `--verify-snapshot`, `--fuzz-ticks N --seed S`, `--record-inputs <file.bin>`, `--replay-inputs <file.bin>`, `--export-wav <file.wav>`, `--trace-out <file.json>`, `--profile`, `--window` (XInput gamepad, F1 stats overlay, F2 live **Entity Inspector** / Context Window, F3 debug, F12 screenshot, M mute, +/- volume, live hot-reload for DLL, HLSL, `style.json`, and `input_map.json`). |
| `geai_agent context-dump <dll_path> [--ticks N]` | Export low-token live semantic entity/world context as JSON. |
| `geai_agent diff-png <a.png> <b.png> [--out diff.png] [--threshold T]` | Compare two PNGs pixel-by-pixel, reporting `diff_pixels`, `max_channel_diff`, `mae`, and `psnr_db` as JSON. Optionally writes a red/green visual diff PNG (`--out`). Exits `0` if `mae <= threshold` (default `0.0`), else `1`. |
| `geai_agent inspect-dll <dll_path>` | Load a gameplay DLL via `ModuleHost` and print JSON with `api_version`, `module_name`, `system_count`, `manifests` (including masks, `after`, events, `owned_files`), and `conflicts` analysis. |
| `geai_agent benchmark <dll_path> [dll2 ...] [--ticks 3600] [--trace-out <file.json>]` | Run `N` headless simulation ticks without GPU/PNG overhead and output JSON with `total_ms`, `avg_us`, `p99_us`, `ticks_per_sec`, `state_hash`, and `memory_stats` (`MemoryTracker`), with optional Chrome Trace JSON export. |
| `geai_agent scaffold <game_dir> <system_name> --phase <phase> --owner <agent> [--3d] [--with-shader]` | Generate a ready-to-compile ABI v5.0 system `.cpp` and matching `.manifest.json`. `--3d` emits `set_camera_3d`/`emit_mesh_3d`/`emit_light_3d` boilerplate; `--with-shader` generates a `ps_5_0` post-process `.hlsl` template and registers it in `owned_files`. |
| `geai_agent render-3d-demo [--out demo3d.png] [--width W] [--height H] [--obj mesh.obj]` | Render the DirectX 11 3D mesh + dynamic lighting + HDR Bloom verification scene headlessly to a PNG. |
| `geai_agent check-shader <file.hlsl> [--entry main] [--profile ps_5_0]` | Compile-check an HLSL shader using the D3D11/D3DCompiler toolchain with zero warnings/errors. |

### 4.2 `geai_studio` (Blueprint Games & Level Tools)

| Command | Purpose |
|---|---|
| `geai_studio check <game.json> [--json]` | Validate blueprint strictly and run automated headless playtest (exit code `1` on error). |
| `geai_studio play <game.json>` | Open the game at 60 FPS (F3 debug overlay, F4 level editor, F5 restart, F9 undo, F12 PNG screenshot). |
| `geai_studio export <game.json> [game.exe]` | Bundle a blueprint into a standalone executable (no engine, AI, or API key required). |
| `geai_studio sprite <game.json> <NAME> <picture.png> [--frames N]` | Import PNG/JPEG/BMP sprite (optional `N`-frame horizontal strip). |
| `geai_studio schema` | Print the full `geai.blueprint/1` JSON schema. |

### 4.3 `geai_cli` (Headless Core)

Core-only headless runner linking solely `geai_core`. Used for deterministic simulation checks, C ABI inspection (`engine_api.h` / `geai.dll`), and polyglot CLI/daemon SDKs (`examples/python/geai.py`, `examples/python/geai_gym.py`, `examples/typescript/geai.ts`, `examples/csharp/GeaiAgentClient.cs`).

---

## 5. The 15–40 Sub-Agent Parallel Swarm Protocol

To build complex games in parallel without merge conflicts or silent data races, partition work using **strict file ownership + explicit ECS manifests**.

### Step 1 — Partition into Non-Overlapping Files

Assign each sub-agent a disjoint vertical slice under `games/<game_name>/`:

- `games/<game_name>/systems/<system>.cpp` — One system implementation per agent.
- `games/<game_name>/shaders/<shader>.hlsl` — Custom HLSL shaders (owned by the rendering/lighting agent).
- `games/<game_name>/levels/<level>.json` — Level data (one agent per level or world zone).
- `games/<game_name>/manifests/<system>.manifest.json` — Exactly one manifest declaring that agent's contract.

No two agents may list the same path in `owned_files`.

### Step 2 — Declare Your Manifest Contract

Every agent writes `games/<game_name>/manifests/<name>.manifest.json` matching `geai::conflict::load_manifest_directory`:

```json
{
  "name": "movement",
  "owner_agent": "agent-movement",
  "phase": "simulation",
  "reads": ["transform", "velocity", "collider"],
  "writes": ["transform", "velocity"],
  "after": [],
  "owned_files": ["games/neon_crypt/systems/movement.cpp"]
}
```

- **Valid `phase` values** (executed in order):
  `"input"`, `"ai"`, `"simulation"`, `"physics"`, `"post_physics"`, `"render"`, `"ui"`
- **Valid component names** (`reads` / `writes`):
  `"transform"`, `"velocity"`, `"collider"`, `"tag"`, `"health"`, `"light"`, `"particles"`, `"inventory"`, `"ai"`, `"camera"`, `"audio"`, `"ui"`
- **`after`**: List of manifest `name`s that must execute before this system. Any write-write or read-write overlap with another system in the same or earlier phase MUST be explicitly ordered via `after`.
- **`owned_files`**: Repo-relative paths owned exclusively by `owner_agent`.

### Step 3 — Mandatory Gatekeeper Before Merging

Before integrating any sub-agent's branch or finishing a task, run **all five** checks in order:

```powershell
# 1. Static multi-agent conflict & DAG check (must exit 0)
.\build\debug\geai_agent.exe verify-conflicts games\neon_crypt\manifests --check-files --repo-root .

# 2. Strict C++20 build (/W4 /WX /permissive- /fp:precise)
cmake --build --preset debug

# 3. Full unit test suite
ctest --preset debug --output-on-failure

# 4. Headless gameplay DLL simulation + determinism, snapshot & contact-strip gates
.\build\debug\geai_agent.exe module-run build\debug\neon_crypt.dll --ticks 180 --frames 4 --debug --verify-determinism --verify-snapshot --out strip.png
```

5. **Visual inspection**: Open `strip.png` with your own Vision / `read_file` tool and confirm:
   - Entities spawn, move, and respond across frames 1–4.
   - Dynamic lighting, particles, and HUD render cleanly with no clipping or black screens.
   - Debug bounding boxes (`--debug`) match rendered sprites/meshes.

If you edited any `.hlsl` file, also run:

```powershell
.\build\debug\geai_agent.exe check-shader games\neon_crypt\shaders\neon_crypt.hlsl
```

---

## 6. Reference Layout (`games/neon_crypt/`)

```text
games/neon_crypt/
├── neon_crypt_module.cpp          # ABI v5.0 DLL entry & manifest table
├── neon_crypt_state.hpp           # Shared POD persistent state & helpers
├── manifests/
│   ├── ai_boss.manifest.json      # phase: ai           | writes: ai, velocity
│   ├── movement.manifest.json     # phase: simulation   | writes: transform, velocity
│   ├── combat.manifest.json       # phase: post_physics | writes: health, audio
│   ├── inventory.manifest.json    # phase: post_physics | writes: inventory
│   ├── particles.manifest.json    # phase: render       | writes: particles
│   ├── lighting.manifest.json     # phase: render       | writes: light (owns .hlsl)
│   └── hud.manifest.json          # phase: ui           | writes: ui
├── systems/                       # One C++20 system file per manifest
└── shaders/                       # Custom HLSL shaders
```
