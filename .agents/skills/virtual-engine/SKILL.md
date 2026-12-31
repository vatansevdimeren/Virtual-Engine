---
name: virtual-engine
description: >-
  Build, iterate, visually audit, and ship deterministic 2D/2.5D/3D C++20 games
  with Virtual Engine (GameEngineForAI) using its zero-MCP CLI (geai_agent),
  hot-reloadable multi-DLL ABI v5.2 runtime, DirectX 11 headless vision QA,
  and conflict-free parallel sub-agent swarm protocol.
metadata:
  version: "10.2.0"
  abi: "5.2"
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
2. **Scaffold a new non-slop game** with art direction contract (`style.json`), ABI v5.2 module, manifest, and smoke scenario (supports `keys`, `mouse_x/y`, `lmb`/`rmb`):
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

## Runtime & RL Highlights (v10.2.0 / ABI v5.2)

- **ABI v5.2 Host Callbacks (114 total, `GEAI_MODULE_API_VERSION == 5u`, `GEAI_MODULE_ABI_MINOR == 2u`)**:
  - **Geometry & Instancing**: 4 new built-in primitives (`GEAI_MESH_CONE=4`, `CAPSULE=5`, `TORUS=6`, `WEDGE=7`), `update_mesh_3d` (dynamic vertex/index updates), `emit_mesh_3d_instanced` (GPU instanced rendering + instanced shadow casters).
  - **Lighting, VFX & Decals**: `set_directional_light_3d` (standalone sun light independent of skybox), `emit_billboard_3d_ex` (roll rotation, sprite-sheet UV rect, soft edge fade), `emit_decal_3d_ex` (oriented normal decals for walls/slopes/ceilings), `emit_trail_3d` (camera-facing 3D ribbon trails).
  - **3D Physics (OBB-aware 15-axis SAT)**: `physics_3d_set_body_material` (friction/restitution), `physics_3d_set_body_filter` (`layer_mask`/`collide_mask`/`is_trigger`), `physics_3d_add_joint` / `physics_3d_remove_joint` (Distance & Spring joints), `physics_3d_raycast_all`, `physics_3d_sphere_cast` (plus v5.1 `rot`/`ang_vel`, `apply_impulse_at_point`, `sleeping`, `poll_contacts`).
  - **3D Camera, Rounded UI, 3D Audio & CAS**: `camera_is_aabb_visible_3d` (6-plane frustum culling), `camera_spring_arm_3d` (TPS wall-avoidance camera probe), `emit_ui_rounded_rect`, `emit_ui_circle` (progress arcs/rings), `update_wav_voice_3d_ex` (Doppler pitch shift + occlusion attenuation), `set_post_process_sharpen` (CAS).
  - **Prior ABI v5.1**: `world_to_screen_3d`, `emit_mesh_3d_pbr_v3`, `measure_text`, `emit_text_ex`, `emit_ui_image`.
  - **Prior ABI v4.7–v5.0**: `get_last_error`, `emit_spot_light_3d` (16 GGX cone lights), `physics_3d_add_capsule`, `character_3d_move_and_slide`, `blend_glb_animations`, `emit_mesh_3d_skinned_pbr_v2`, `camera_screen_to_ray_3d`, and `nav_3d_*`.
- **Phase A Integrations (v10.2.0)**: Contrast Adaptive Sharpening (`PostProcessConfig::sharpen_strength`), Chrome Trace export (`geai/trace_export.hpp`, `--trace-out <file.json>` on `module-run`/`benchmark`), declarative 3D levels (`geai/level_3d.hpp`, `level3d-validate`, `level3d-preview`, `level3d-patch`), and procedural 3D mesh recipes with turntable previews (`geai/procedural_mesh_3d.hpp`, `asset-gen-3d --mesh-json --preview-out --size`).
- **DX11 Renderer (v10+)**: 1024-slot `pixel_art`-aware deduplicated texture cache, 3-wave horizontal Gerstner water, height+exponential atmospheric fog, `ddx`/`ddy` normal-reconstructed SSAO, **2-level multi-mip HDR Bloom pyramid** + **CAS**, automatic mipmaps, 16× anisotropic filtering, back-to-front alpha sorting, and GPU timing queries.
- **QA, DX & Polyglot SDKs**: Structured `anomaly_details` (`tick`, `callback`, `reason`) in `module-run`/`qa-gate`/`test-scenario`, full keyboard/mouse (`keys`, `mouse_x/y`, `lmb`/`rmb`) in `smoke.scenario.json`, auto MSVC `vcvars64.bat` detection in `build-game`, `playtest-bot --visual-audit --out heatmap.json`, `tools/install.ps1` PATH installer, `debug-asan` CMake preset, and CLI/daemon parity across Python, TypeScript, and C#.
- **Showcases, Live Window & Hot-Reload**: `cyber_arena` features an articulated 6-bone GPU-skinned cyber-mech hero (`emit_mesh_3d_skinned_pbr_v2`), capsule character controller, and dynamic arena spotlights. F2 **Entity Inspector** (`context_window.cpp`) plus live hot-reload for DLL, HLSL, `style.json`, and `input_map.json`.

## Common Mistakes

- **Skipping null-checks on ABI callbacks**: Every function pointer in `GeaiHostContext` is nullable; always check `if (host && host->emit_quad)` before calling.
- **Unordered write-write hazards across systems**: Two systems writing the same component in the same phase will fail `verify-conflicts` unless ordered with `after`.
- **Ignoring headless visual inspection**: Passing compilation does not prove the camera, lighting, or HUD is visible. Always render a 4-frame contact strip (`--out strip.png`) and inspect it.
- **Hardcoding `&&` in Windows PowerShell 5.1**: Wrap MSVC `vcvars64.bat` chains in `cmd /c "..."` or use `;` with `$LASTEXITCODE` checks.
