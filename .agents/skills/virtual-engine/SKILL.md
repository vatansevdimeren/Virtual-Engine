---
name: virtual-engine
description: >-
  Build, iterate, visually audit, and ship deterministic 2D/2.5D/3D C++20 games
  with Virtual Engine (GameEngineForAI) using its zero-MCP CLI (geai_agent),
  hot-reloadable multi-DLL ABI v5.6 runtime, DirectX 11 headless vision QA,
  and conflict-free parallel sub-agent swarm protocol.
metadata:
  version: "11.0.0"
  abi: "5.6"
  repository: "https://github.com/vatansevdimeren/Virtual-Engine"
  license: "MIT"
---

# Virtual Engine (`geai_agent`) — AI-First C++20 Game Development Skill

## Overview

Virtual Engine is a zero-dependency, bare-metal C++20 / DirectX 11 game engine engineered specifically for autonomous AI coding agents (Claude Code, Codex, Antigravity, Cursor, Gemini CLI). Every build, asset generation step, headless GPU render, Set-of-Mark visual audit, playtest bot run, and multi-agent conflict check runs locally via a single CLI (`geai_agent.exe`) with **zero MCP servers** and **zero external API keys**.

## Prerequisites

- Windows 10/11 with Visual Studio 2022 (MSVC C++20) and CMake/Ninja, or a prebuilt `geai_agent.exe` release bundle.
- Build once before iterating:
  ```powershell
  cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release && cmake --build --preset release'
  ```

## Quick Start (Zero-to-Playable Game)

1. **Discover engine capabilities** (machine-readable JSON):
   ```powershell
   .\build\release\geai_agent.exe capabilities
   ```
2. **Scaffold a new non-slop game** with art direction contract (`style.json`), ABI v5.6 module, manifest, and smoke scenario (supports `keys`, `mouse_x/y`, `lmb`/`rmb`):
   ```powershell
   .\build\release\geai_agent.exe new-game games\my_game --name my_game --template topdown --style tactical_clean
   ```
   Supported templates: `topdown`, `platformer`, `fps3d`, `racing3d`.
   Supported style presets: `tactical_clean`, `pixel_art`, `noir`, `cozy_pastel`, `retro_crt`, `cyberpunk`, `custom`.
3. **Generate procedural 2D/3D/audio assets** driven by `style.json`:
   ```powershell
   .\build\release\geai_agent.exe asset-gen games\my_game\assets\hero.png --kind hd_hero --size 128 --style games\my_game\style.json
   .\build\release\geai_agent.exe asset-gen-3d games\my_game\assets\crate.glb --kind crate
   .\build\release\geai_agent.exe asset-gen-3d games\my_game\assets\prop.glb --mesh-json prop.recipe.json --preview-out prop_turntable.png --size 256
   .\build\release\geai_agent.exe sfx-gen games\my_game\assets\laser.wav --kind laser
   ```
4. **Build the gameplay DLL** (`build-game` auto-detects MSVC `vcvars64.bat`, outputs to `games\my_game\build\Release\my_game.dll`) and run headless simulation + visual QA:
   ```powershell
   .\build\release\geai_agent.exe build-game games\my_game --config Release
   .\build\release\geai_agent.exe module-run games\my_game\build\Release\my_game.dll --ticks 180 --frames 4 --debug --verify-determinism --verify-snapshot --out strip.png
   ```
5. **Inspect `strip.png` visually** and run the master QA gate before finishing:
   ```powershell
   .\build\release\geai_agent.exe qa-gate games\my_game\build\Release\my_game.dll --manifests games\my_game\manifests --scenario games\my_game\smoke.scenario.json --style games\my_game\style.json --repo-root .
   ```

## Core Workflow (Single-Agent & Swarm)

### 1. Art Direction & Anti-Slop Contract
- Always define or initialize `style.json` via `geai_agent style-init` or `new-game`.
- Never ship flat untextured rectangles or black screens; run `geai_agent audit-visual strip.png --frames 4 --style style.json` and require a passing score.

### 1.5 Visual / Look-Dev Labs (`vfx-*`, `mat-*`, `fx-*`)
- Iterate and visually verify particles, materials, and post-FX in the isolated DX11 Visual Labs (shared `lookdev_stage.hpp`) **before** wiring them into gameplay DLLs:
  ```powershell
  # Particle / VFX Lab (timeline contact strip, converts via geai::vfx::to_abi_emitter_desc)
  .\build\debug\geai_agent.exe vfx-init fx.vfx.json --preset explosion --overwrite
  .\build\debug\geai_agent.exe vfx-preview fx.vfx.json --out vfx_strip.png --frames 6 --audit-visual

  # Material / PBR Shaderball Lab (3-panel: SHADERBALL, LIGHT ROTATED, MULTI-SHAPE)
  .\build\debug\geai_agent.exe mat-init steel.mat.json --preset brushed_steel --overwrite
  .\build\debug\geai_agent.exe mat-preview steel.mat.json --out mat_strip.png --audit-visual

  # Post-FX / Shader Lab (2-panel BEFORE / AFTER + optional custom_hlsl)
  .\build\debug\geai_agent.exe fx-init look.fx.json --preset cyberpunk_bloom --overwrite
  .\build\debug\geai_agent.exe fx-preview look.fx.json --out fx_strip.png --audit-visual
  ```

### 2. Parallel Multi-Agent Partitioning (15–40 Sub-Agents)
- Give each sub-agent **strictly disjoint files**:
  - `games/<game>/systems/<system>.cpp`
  - `games/<game>/manifests/<system>.manifest.json`
  - Optional: `games/<game>/shaders/<shader>.hlsl` or `games/<game>/levels/<level>.json`
- Scaffold new systems with `geai_agent scaffold games/<game> <system> --phase <phase> --owner <agent> [--3d] [--with-shader]`.
- Declare exact `reads`, `writes`, `after`, `events_published`, `events_subscribed`, and `owned_files` in each manifest.
- Enforce static conflict-freedom before every merge:
  ```powershell
  .\build\release\geai_agent.exe verify-conflicts games\<game>\manifests --check-files --repo-root .
  ```

### 3. Stateful Interactive Inspection (`daemon` + Vision QA)
- For iterative debugging without restarting the runtime, launch `geai_agent daemon` (newline-delimited JSON-RPC over stdin/stdout): `session_open`, `session_step`, `session_inspect`, `session_screenshot`, `session_snapshot_save`, `session_snapshot_restore`, `session_close`.
- Use `--som --som-json entities.json` (Set-of-Mark entity labels), `--multi-cam` (1×3 multi-angle 3D strip: main, overhead, isometric), and `--debug-view <lit|depth|normal|wireframe>` to diagnose 3D geometry, lighting, and UI alignment.

### 4. Mandatory Verification Gate (Before Every Commit)
1. `geai_agent verify-conflicts <manifest_dir> --check-files --repo-root .` (exit 0)
2. `cmake --build --preset debug` (0 warnings under `/W4 /WX /permissive- /fp:precise`)
3. `ctest --preset debug --output-on-failure` (0 failures, 0 CRT memory leaks)
4. `geai_agent module-run <dll> --ticks 180 --frames 4 --debug --verify-determinism --verify-snapshot --out strip.png`
5. Visually inspect `strip.png` (and run `geai_agent check-shader <file.hlsl>` if any shader changed).

### 5. Packaging & Distribution
- Bundle `.gpak` assets and standalone playable Windows build:
  ```powershell
  .\build\release\geai_agent.exe package games\my_game\build\Release\my_game.dll --out dist\my_game
  ```

## Runtime & RL Highlights (v11.0.0 / ABI v5.6)

- **ABI v5.6 Host Callbacks (166 total, `GEAI_MODULE_API_VERSION == 5u`, `GEAI_MODULE_ABI_MINOR == 6u`, +16 new)**:
  - **Mesh LOD Groups + Automatic Frustum Culling (v5.6)**: `mesh_lod_group_create`, `emit_mesh_3d_lod` (Gribb-Hartmann frustum sphere cull + distance-hysteresis LOD selection), `mesh_lod_group_destroy`.
  - **Verlet Cloth / Rope / Chain 3D (v5.6)**: `verlet_chain_3d_create`, `verlet_chain_3d_set_pin`, `verlet_chain_3d_step`, `verlet_chain_3d_destroy`.
  - **Dynamic Atmosphere Stepping (v5.6)**: `step_atmosphere_3d` (advances 24h day/night clock, weather crossfades, wind gusts, lightning, and feeds wind parameters to foliage shaders).
  - **Non-Blocking UDP Peer + Deterministic Rollback Netcode (v5.6)**: `net_udp_bind`, `net_udp_send`, `net_udp_recv`, `net_udp_close`, `net_rollback_create`, `net_rollback_submit_input`, `net_rollback_step`, `net_rollback_destroy`.
  - **Prior ABI v5.5**: `set_post_process_v4` (`GeaiPostProcessV4`: **SSR**, **1024×1024 Primary Spot-Light Shadow Map** with 3×3 PCF, customizable **Toon Outline Ink Color**), `vehicle_3d_create`/`step`/`get_state`/`destroy`, `camera_rig_3d_create`/`update`/`add_trauma`/`destroy`, `ik_solve_fabrik_3d`, `set_time_of_day_3d`, `audio_set_bus_lowpass` (now filters SFX (1), Music (2), and Ambient (3) buses independently before summing into Master (0)).
  - **Prior ABI v5.4**: `set_post_process_v3` (**AgX / ACES / Neutral** `GeaiTonemapMode`, 8-tap bokeh **Depth-of-Field**, 12-tap radial **Volumetric Sun Shafts**), `physics_3d_set_terrain`, `physics_3d_set_body_flags`, `physics_3d_add_joint_ex` (**Fixed / Hinge / Slider**), `physics_3d_debug_draw`, and persistent **3D particle emitters** (`particle_3d_create_emitter`/`update_emitter`/`burst`/`step`/`destroy_emitter`).
  - **Prior ABI v5.3**: `set_viewport_3d`, `create_terrain_3d`, `terrain_3d_sample_height`, `spline_3d_create`/`sample`/`destroy`, `ik_solve_two_bone_3d`, `physics_3d_get_body_vel`, `physics_3d_set_body_pos`, `physics_3d_add_force`, `physics_3d_add_torque`, `emit_sfx_material_3d`, `audio_3d_add_reverb_zone`, `audio_3d_clear_reverb_zones`.
  - **Prior ABI v5.2**: 4 built-in primitives (`GEAI_MESH_CONE=4`, `CAPSULE=5`, `TORUS=6`, `WEDGE=7`), `update_mesh_3d`, `emit_mesh_3d_instanced` (+ shadow casters), `set_directional_light_3d`, `emit_billboard_3d_ex`, `emit_decal_3d_ex`, `emit_trail_3d`, OBB-aware 15-axis SAT (`physics_3d_set_body_material`, `physics_3d_set_body_filter`, `physics_3d_add_joint`/`remove_joint`, `physics_3d_raycast_all`, `physics_3d_sphere_cast`), `camera_is_aabb_visible_3d`, `camera_spring_arm_3d`, `emit_ui_rounded_rect`, `emit_ui_circle`, `update_wav_voice_3d_ex`, and `set_post_process_sharpen` (CAS).
  - **Prior ABI v5.1**: `world_to_screen_3d`, `emit_mesh_3d_pbr_v3`, `measure_text`, `emit_text_ex`, `emit_ui_image`, rigid-body `rot`/`ang_vel`, `apply_impulse_at_point`, `sleeping`, `poll_contacts`.
  - **Prior ABI v4.7–v5.0**: `get_last_error`, `emit_spot_light_3d` (16 GGX cone lights), `physics_3d_add_capsule`, `character_3d_move_and_slide`, `blend_glb_animations`, `emit_mesh_3d_skinned_pbr_v2`, `camera_screen_to_ray_3d`, and `nav_3d_*`.
- **DX11 AAA Visual Upgrades (v11.0.0)**: **`GEAI_SHADING_FOLIAGE` (3)** (GPU vertex wind sway driven by world time/wind vector + sun-backlit subsurface translucency) and **`GEAI_SHADING_TERRAIN_SPLAT` (4)** (height/slope-based procedural triplanar rock, grass/soil, and high-altitude snow splatting in a single pass), plus **3-Cascade Directional Shadow Map Atlas (`3072×1024`, `ShadowConfig3D::cascade_count`, texel-snapped nested cascades with per-tile 3×3 PCF)**, **1024×1024 Primary Spot-Light Shadow Map** (3×3 PCF), **`set_post_process_v4`** (**Screen-Space Reflections (SSR)** + customizable **Toon Outline Ink Color**), **`set_post_process_v3`** (**AgX / ACES / Neutral** tonemapping, 8-tap bokeh DoF, 12-tap radial Volumetric Sun Shafts), hemisphere sky/horizon/ground IBL + Fresnel specular sky reflection in `kMesh3DPS`, true inverted-hull back-face toon outline pass, and upgraded 3-wave Gerstner water shader. Also includes 1024-slot `pixel_art`-aware texture cache, height+exponential atmospheric fog, `ddx`/`ddy` normal-reconstructed SSAO, **2-level multi-mip HDR Bloom pyramid** + **CAS**, automatic mipmaps, 16× anisotropic filtering, back-to-front alpha sorting, and GPU timing queries.
- **Phase A Tooling (v10.2.0+)**: Contrast Adaptive Sharpening (`PostProcessConfig::sharpen_strength`), Chrome Trace export (`geai/trace_export.hpp`, `--trace-out <file.json>` on `module-run`/`benchmark`), declarative 3D levels (`geai/level_3d.hpp`, `level3d-validate`, `level3d-preview`, `level3d-patch`), and procedural 3D mesh recipes with turntable previews (`geai/procedural_mesh_3d.hpp`, `asset-gen-3d --mesh-json --preview-out --size`).
- **QA, DX & Polyglot SDKs**: `geai_agent capabilities` reports `11.0.0` / `5.6` with all 41 CLI commands and 166 ABI v5.6 callbacks; **240/240 CTests** (120 Debug + 120 Release, including `test_abi_v56`); structured `anomaly_details` (`tick`, `callback`, `reason`) in `module-run`/`qa-gate`/`test-scenario`, full keyboard/mouse (`keys`, `mouse_x/y`, `lmb`/`rmb`) in `smoke.scenario.json`, auto MSVC `vcvars64.bat` detection in `build-game`, `playtest-bot --visual-audit --out heatmap.json`, `tools/install.ps1` PATH installer, `debug-asan` CMake preset, atomic Windows rename retry in `geai_studio_lib` (`files.cpp`) + isolated temp dir in `test_studio`, and Python (`geai.py`), TypeScript (`geai.ts`), and C# (`GeaiAgentClient.cs`) SDKs (`examples/{python,typescript,csharp}/README.md` synced to `v11.0.0 / ABI v5.6`).
- **Showcases, Live Window & Hot-Reload**: `games/{apex_horizon,cyber_arena,neon_crypt}` synced to `v11.0.0 / ABI v5.6`, plus `games/vfx_showcase` (PyroForge BEFORE/AFTER Particle Lab showcase DLL). `cyber_arena` features an articulated 6-bone GPU-skinned cyber-mech hero (`emit_mesh_3d_skinned_pbr_v2`), capsule character controller, and dynamic arena spotlights. F2 **Entity Inspector** (`context_window.cpp`) plus live hot-reload for DLL, HLSL, `style.json`, and `input_map.json`.

## Common Mistakes

- **Skipping null-checks on ABI callbacks**: Every function pointer in `GeaiHostContext` is nullable; always check `if (host && host->emit_quad)` before calling.
- **Unordered write-write hazards across systems**: Two systems writing the same component in the same phase will fail `verify-conflicts` unless ordered with `after`.
- **Ignoring headless visual inspection**: Passing compilation does not prove the camera, lighting, or HUD is visible. Always render a 4-frame contact strip (`--out strip.png`) and inspect it.
- **Hardcoding `&&` in Windows PowerShell 5.1**: Wrap MSVC `vcvars64.bat` chains in `cmd /c "..."` or use `;` with `$LASTEXITCODE` checks.
