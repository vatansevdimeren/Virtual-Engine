---
name: virtual-engine
description: >-
  Build, iterate, visually audit, and ship deterministic 2D/2.5D/3D C++20 games
  with Virtual Engine (GameEngineForAI) using its zero-MCP CLI (geai_agent),
  hot-reloadable multi-DLL ABI v5.1 runtime, DirectX 11 headless vision QA,
  and conflict-free parallel sub-agent swarm protocol.
metadata:
  version: "10.0.1"
  abi: "5.1"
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
2. **Scaffold a new non-slop game** with art direction contract (`style.json`), ABI v5.1 module, manifest, and smoke scenario:
   ```powershell
   .\build\release\geai_agent.exe new-game games\my_game --name my_game --template topdown --style tactical_clean
   ```
   Supported templates: `topdown`, `platformer`, `fps3d`, `racing3d`.
   Supported style presets: `tactical_clean`, `pixel_art`, `noir`, `cozy_pastel`, `retro_crt`, `cyberpunk`, `custom`.
3. **Generate procedural 2D/3D/audio assets** driven by `style.json`:
   ```powershell
   .\build\release\geai_agent.exe asset-gen games\my_game\assets\hero.png --kind hd_hero --size 128 --style games\my_game\style.json
   .\build\release\geai_agent.exe asset-gen-3d games\my_game\assets\crate.glb --kind crate
   .\build\release\geai_agent.exe sfx-gen games\my_game\assets\laser.wav --kind laser
   ```
4. **Build the gameplay DLL** (`build-game`, outputs to `games\my_game\build\Release\my_game.dll`) and run headless simulation + visual QA:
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

## Runtime & RL Highlights (v10.0.1 / ABI v5.1)

- **ABI v5.1 Callbacks (93 nullable)**: Adds `physics_3d_get_body_rot`, `physics_3d_apply_impulse_at_point`, `physics_3d_poll_contacts`, `camera_world_to_screen_3d`, `emit_mesh_3d_pbr_v3`, `emit_billboard_3d_ex`, `set_directional_light_3d`, `measure_text`, `emit_ui_image`, and `emit_text_ex` on top of ABI v4.7–v5.0.
- **3D Level & Profiling CLI (32 commands)**: Adds `level3d-validate`, `level3d-preview`, `level3d-patch`, and `module-run --trace-out <file.json>` (Chrome Trace export).
- **ABI v4.7–v4.11 Callbacks**: Structured `get_last_error` host callback (ABI v4.10), **3D spot lights** (`emit_spot_light_3d` / `GeaiSpotLight3D`, up to 16 Cook-Torrance GGX cone lights with inner/outer falloff), **3D capsule physics & character controller** (`physics_3d_add_capsule`, `character_3d_move_and_slide` / `GeaiCharMoveResult3D`: deterministic gravity, wall-sliding, ceiling stop, auto step-up), **skeletal animation crossfade** (`blend_glb_animations` with 3×3 orthonormalization), dynamic 3D rigid-body physics (`physics_3d_add_dynamic_box`, `physics_3d_add_sphere`, `physics_3d_remove_body`, `physics_3d_step`, `physics_3d_get_body_pos`, `physics_3d_set_body_vel`), GPU-skinned PBR v2 (`emit_mesh_3d_skinned_pbr_v2`), 3D screen-to-ray picking (`camera_screen_to_ray_3d`), and live 3D NavMesh pathfinding (`nav_3d_clear`, `nav_3d_add_poly`, `nav_3d_find_path`).
- **DX11 Renderer (v10+)**: 1024-slot `pixel_art`-aware deduplicated texture cache, 3-wave horizontal Gerstner water, height+exponential atmospheric fog, `ddx`/`ddy` normal-reconstructed SSAO, **2-level multi-mip HDR Bloom pyramid** (half-res + quarter-res ping-pong Gaussian/Kawase composite), **Contrast Adaptive Sharpening (CAS)**, automatic mipmaps, 16× anisotropic filtering, back-to-front alpha sorting, and GPU timing queries.
- **Showcases, Live Window & Hot-Reload**: `cyber_arena` now features an articulated 6-bone GPU-skinned cyber-mech hero (`emit_mesh_3d_skinned_pbr_v2`), capsule character controller, and dynamic arena spotlights. F2 **Entity Inspector** (`context_window.cpp`) plus live hot-reload for DLL, HLSL, `style.json`, and `input_map.json`.
- **QA, Tooling & Polyglot SDKs**: `geai_agent playtest-bot --visual-audit --out heatmap.json`, `geai_agent build-game`, `tools/install.ps1` PATH installer, `debug-asan` CMake preset, and CLI/daemon parity across Python (`examples/python/geai.py`, `geai_gym.py`), TypeScript (`examples/typescript/geai.ts`), and C# (`examples/csharp/GeaiAgentClient.cs`).

## Common Mistakes

- **Skipping null-checks on ABI callbacks**: Every function pointer in `GeaiHostContext` is nullable; always check `if (host && host->emit_quad)` before calling.
- **Unordered write-write hazards across systems**: Two systems writing the same component in the same phase will fail `verify-conflicts` unless ordered with `after`.
- **Ignoring headless visual inspection**: Passing compilation does not prove the camera, lighting, or HUD is visible. Always render a 4-frame contact strip (`--out strip.png`) and inspect it.
- **Hardcoding `&&` in Windows PowerShell 5.1**: Wrap MSVC `vcvars64.bat` chains in `cmd /c "..."` or use `;` with `$LASTEXITCODE` checks.
