<div align="center">

# Virtual Engine (`GameEngineForAI`)

### The Zero-Dependency C++20 / DirectX 11 Game Engine Built for AI Coding Agents

[![CI](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/vatansevdimeren/Virtual-Engine?include_prereleases&label=Release&color=2563eb)](https://github.com/vatansevdimeren/Virtual-Engine/releases)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20DirectX%2011-00599C?logo=cplusplus)](CMakeLists.txt)
[![Dependencies](https://img.shields.io/badge/Dependencies-0%20Third--Party-10b981)](#guarantees--license)
[![Zero MCP](https://img.shields.io/badge/MCP%20Servers-0%20Required-8b5cf6)](.agents/skills/virtual-engine/SKILL.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero third-party libraries · Zero MCP servers · Hot-reloadable Multi-DLL ABI v5.6 · Headless DX11 Vision-QA · 15–40 Parallel Sub-Agent Swarm Protocol**

[Showcase](#visual-showcase) · [Why AI-First?](#why-virtual-engine) · [Quick Start](#quick-start-windows--vs-2022) · [AI Agent Workflow](#zero-to-playable-in-4-commands) · [Architecture](#architecture--capabilities) · [SDKs & RL](#polyglot-sdks--vectorized-rl)

</div>

---

## Visual Showcase

Every screenshot below is rendered natively by Virtual Engine's **zero-dependency DirectX 11 GPU renderer** (PBR v2, 2048×2048 rotated Gaussian PCF soft shadows, 16× anisotropic mipmaps, SSAO, HDR Bloom, Gerstner water, GPU skinning & instancing):

| 2.5D Action-Roguelike (`neon_crypt.dll`) | 3D Skinned Arena (`cyber_arena.dll`) |
| :---: | :---: |
| ![Neon Crypt 2.5D — DX11 HDR Bloom + Dynamic 2D Lights + 7-System DLL](docs/media/neon_crypt_dx11_strip.png) | ![Cyber Arena 3D — DX11 Skinned PBR v2 Hero + Spot Lights + HDR Bloom](docs/media/cyber_arena_dx11_strip.png) |
| *7 hot-reloadable C++20 systems, dynamic 2D lights & shadows, HDR bloom, spatial SFX* | *Articulated 6-bone GPU-skinned cyber-mech hero, capsule controller, dynamic arena spotlights* |

| 3D Open-Canyon Rover (`apex_horizon.dll`) | Live Interactive Engine Context Window (`F2`) |
| :---: | :---: |
| ![Apex Horizon 3D — Procedural Terrain + Soft Shadows + Skybox + PBR + Water + Decals](docs/media/apex_horizon_dx11_strip.png) | ![Live Interactive Engine Context Window (F2)](docs/media/neon_crypt_context_window.png) |
| *Procedural terrain, rotated PCF soft shadows, Gerstner water, decals, Set-of-Mark (`--som`)* | *Pause/Step, Snapshot/Restore, live DLL & HLSL hot-reload, Bloom & Audio controls* |

| 3D Sunlit Action-Adventure (`solaris_citadel.dll`) | Solaris Citadel — 1×3 Multi-Cam (`--multi-cam`) |
| :---: | :---: |
| ![Solaris Citadel 3D — High-Contrast Sunlit Mediterranean Temple + GPU Skinned Hero & Golems + Physics3D](docs/media/solaris_citadel_dx11_strip.png) | ![Solaris Citadel 3D — Main, Overhead & Isometric Multi-Cam Capture](docs/media/solaris_citadel_multicam.png) |
| *6-system ABI v5.1 DLL, 10-bone hero & 8-bone golem GPU skinning, Physics3D props, NavMesh AI, dynamic time-of-day* | *1×3 multi-cam (main, overhead, isometric), 32-bit HDR/bloom, 4-tap rotated PCF shadows, Gerstner sea* |

---

## Why Virtual Engine?

Traditional engines (Unreal, Unity, Godot) are designed for humans clicking inside visual editors. Coding agents (Claude Code, Codex, Gemini CLI, Cursor, Antigravity) get stuck on opaque binary scenes, merge conflicts, and "AI slop" visuals. **Virtual Engine flips the design so AI agents are first-class citizens:**

| Pain Point for AI Agents | Traditional GUI Engines | Virtual Engine (`v11.0.0` / `ABI v5.6`) |
|---|---|---|
| **Setup & Tooling** | Heavy SDKs, plugins, fragile MCP bridges | **1 local CLI (`geai_agent.exe`, 41 commands)** + persistent JSON-RPC `daemon`, **0 MCPs, 0 external deps** |
| **Parallel Multi-Agent Coding** | Merge conflicts & silent ECS data races | **Hot-reloadable Multi-DLL ABI** + static DAG conflict checker (`verify-conflicts`) for **15–40 parallel agents** |
| **Visual Self-Verification** | Agents fly blind after compiling | **Headless DX11 PNG contact strips**, **Set-of-Mark (`--som`)**, **1×3 multi-cam**, depth/normal/wireframe views & **automated `audit-visual` anti-slop gate** |
| **Automated Playtesting** | Manual human QA | **Closed-loop `playtest-bot --visual-audit`**, scripted `smoke.scenario.json` (`keys`/`mouse_x/y`/`lmb`/`rmb`), structured **`anomaly_details`** & determinism checks |
| **Build & Iterate Speed** | Multi-minute full project rebuilds | **Standalone per-game `CMakeLists.txt`** + **`geai_agent build-game`** (auto `vcvars64.bat`) + live DLL & HLSL hot-reload |

---

## Zero-to-Playable in 4 Commands

Drop [.agents/skills/virtual-engine/SKILL.md](.agents/skills/virtual-engine/SKILL.md) into **Claude Code, Codex, Cursor, Gemini CLI, or Antigravity**, or run directly:

```powershell
# 1. Scaffold a complete ABI v5.6 game (standalone CMakeLists.txt, style.json, input_map.json, manifest, smoke scenario)
.\build\release\geai_agent.exe new-game games\my_game --name my_game --template fps3d --style tactical_clean

# 2. Build the gameplay DLL in one command (auto-detects MSVC vcvars64.bat; no root CMakeLists.txt edits needed)
.\build\release\geai_agent.exe build-game games\my_game --config Release

# 3. Run deterministic headless DX11 simulation + Set-of-Mark vision capture + snapshot/restore verification
.\build\release\geai_agent.exe module-run games\my_game\build\Release\my_game.dll --ticks 180 --frames 4 --som --verify-determinism --verify-snapshot --out strip.png

# 4. Run closed-loop autonomous QA bot with DX11 anti-slop visual audit + coverage heatmap export
.\build\release\geai_agent.exe playtest-bot games\my_game\build\Release\my_game.dll --persona combat --ticks 180 --visual-audit --out heatmap.json
```

---

## Quick Start (Windows / VS 2022)

> **Prebuilt Binaries:** Download the latest portable `GameEngineForAI-win64.zip` from [GitHub Releases](https://github.com/vatansevdimeren/Virtual-Engine/releases), or build from source in ~30 seconds:

```powershell
# Configure, build, and run CTests (presets: debug, debug-asan, release, release-avx2)
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release -DGEAI_BUILD_SHARED=ON && cmake --build --preset release && ctest --preset release --output-on-failure -j 4'

# Optional: install built CLI tools to your Windows user PATH
.\tools\install.ps1
```

### Play the Included Showcase Games (60 FPS DX11 + Spatial Audio + Hot-Reload)

```powershell
# 2.5D Action-Roguelike (7-system modular DLL + custom HDR Bloom HLSL + Live Context Window)
.\build\release\geai_agent.exe module-run build\release\neon_crypt.dll --shader games\neon_crypt\shaders\neon_crypt.hlsl --context-window --window

# 3D Action Arena (6-bone GPU-skinned cyber-mech hero + capsule controller + dynamic arena spotlights)
.\build\release\geai_agent.exe module-run build\release\cyber_arena.dll --window

# 3D Open-Canyon Rover (Procedural Terrain + Soft Shadows + Skybox + PBR v2 + Water + Decals + SoM)
.\build\release\geai_agent.exe module-run build\release\apex_horizon.dll --window

# 3D Sunlit Action-Adventure & Physics Sandbox (6-system ABI v5.1 DLL + custom filmic HLSL)
.\build\release\geai_agent.exe module-run games\solaris_citadel\build\Release\solaris_citadel.dll --style games\solaris_citadel\style.json --shader games\solaris_citadel\shaders\solaris_citadel.hlsl --window

# Play any of the 7 English blueprint games in geai_studio (no AI or API key required)
.\build\release\geai_studio.exe play games\golden_hills.json
```

**Window Controls:** `WASD` / `Arrows` move · `Mouse + LMB` / `Space` aim & fire · `RMB` / `Shift` dash · `F1` CPU/GPU telemetry · `F2` interactive **Entity Inspector / Engine Context Window** · `F3` debug hitboxes · `F12` PNG screenshot · `M / + / -` audio · `Esc` quit (XInput gamepads supported).

---

## Architecture & Capabilities

- **Bare-Metal C++20 Core (`geai_core`)**: `VirtualAlloc`/`mmap` arenas (`LinearArena`, `FrameStackAllocator`, `PoolAllocator`), `MemoryTracker`, lock-free Vyukov `JobSystem`, SoA ECS with `memcpy` snapshots, deterministic 2D/3D physics, strict JSON + RFC 6902 patch, 44.1 kHz spatial synthesizer + WAV writer, Chrome Trace exporter (`trace_export.hpp`).
- **Hot-Reloadable Multi-DLL Runtime (`geai_module`, ABI v5.6 — 166 nullable `GeaiHostContext` callbacks)**: Isolated persistent memory arenas, deterministic Event Bus, atomic shadow-copy hot-reload (DLL + HLSL + `style.json` + `input_map.json`), `struct_size` + `abi_minor` forward-compatibility guards, SEH crash guard, structured `get_last_error` & `anomaly_details` diagnostics, path-deduplicated 1024-slot texture cache, **mesh LOD groups + Gribb-Hartmann frustum culling** (`mesh_lod_group_create`, `emit_mesh_3d_lod`, `mesh_lod_group_destroy`), **Verlet cloth/rope/chain 3D** (`verlet_chain_3d_create`/`set_pin`/`step`/`destroy`), **non-blocking UDP peer + deterministic rollback netcode** (`net_udp_bind`/`send`/`recv`/`close`, `net_rollback_create`/`submit_input`/`step`/`destroy`), multi-viewport/split-screen (`set_viewport_3d`), procedural 3D heightmap terrain (`create_terrain_3d`, `terrain_3d_sample_height`), 3D Catmull-Rom splines (`spline_3d_create`/`sample`/`destroy`), two-bone & multi-bone chain 3D IK (`ik_solve_two_bone_3d`, `ik_solve_fabrik_3d` up to 32 joints), OBB-aware 15-axis SAT **3D rigid-body physics** (`physics_3d_set_terrain` live heightmap collider, `physics_3d_set_body_flags` kinematic/CCD/`gravity_scale`, `get_body_vel`, `set_body_pos`, `add_force`, `add_torque`, rotation/angular velocity, `apply_impulse_at_point`, sleep control, per-body material & collision filters, Distance/Spring joints, `physics_3d_add_joint_ex` Fixed/Hinge/Slider, `physics_3d_debug_draw`, `raycast_all`, `sphere_cast`, `poll_contacts`), **4-wheel raycast vehicle physics** (`vehicle_3d_create`/`step`/`get_state`/`destroy`, native terrain heightmap integration) & **capsule character controller** (`character_3d_move_and_slide`), persistent **3D particle emitters** (`particle_3d_create_emitter`/`update_emitter`/`burst`/`step`/`destroy_emitter`, billboard & spinning mesh debris), live 3D **NavMesh pathfinding**, 3D **screen-to-ray picking**, **frustum culling** (`camera_is_aabb_visible_3d`), **spring-arm camera** (`camera_spring_arm_3d`), **Cinemachine-style 3D camera rig** (`camera_rig_3d_create`/`update`/`add_trauma`/`destroy`) & **`world_to_screen_3d`** HUD projection, dynamic **24h atmosphere & weather** (`set_time_of_day_3d` & `step_atmosphere_3d` advancing clock, weather crossfades, wind gusts, lightning & foliage wind params), glTF 2.0 **animation crossfade** (`blend_glb_animations`), full 256-key/raw-mouse/gamepad input, multi-bus WAV voices + independent per-bus **Biquad low-pass filter** (`audio_set_bus_lowpass` on SFX/Music/Ambient before Master) + procedural material foley (`emit_sfx_material_3d`) + 3D reverb zones (`audio_3d_add_reverb_zone`/`clear_reverb_zones`) + `SchroederReverb` + Doppler/occlusion (`update_wav_voice_3d_ex`) + live `set_music_state`, sandboxed atomic `save_write`/`save_read`, `.gpak` VFS, and Set-of-Mark (`report_entity_meta`) + F2 Live **Entity Inspector**.
- **Zero-Dependency DirectX 11 GPU Renderer (`geai_gpu` v11.0)**:
  - **2D / 2.5D**: Instanced textured quads, 64 dynamic point lights, real-time 2D shadow occluders, 4× SSAA HD Vector/SDF sprites, UTF-8/TrueType Font Atlas + styled HUD text (`measure_text`, `emit_text_ex`/`GeaiTextStyle`: alignment, 8-way outline, drop shadow) + textured/rounded/circle UI (`emit_ui_image`, `emit_ui_rounded_rect`, `emit_ui_circle`), GPU FXAA, **2-level multi-mip HDR Bloom pyramid** + **CAS** (`set_post_process_sharpen`) + **`set_post_process_v3`** (**AgX / ACES / Neutral** `GeaiTonemapMode`, 8-tap bokeh **DoF**, 12-tap radial **Volumetric Sun Shafts**) + **`set_post_process_v4`** (**Screen-Space Reflections (SSR)**, **1024×1024 Primary Spot-Light Shadow Map**, customizable **Toon Outline Ink Color**) + hot-reloadable HLSL.
  - **3D**: **3-Cascade Directional Shadow Map Atlas (`3072×1024`, `ShadowConfig3D::cascade_count`, texel-snapped nested cascades with per-tile 3×3 PCF)** + **1024×1024 Primary Spot-Light Shadow Map** (3×3 PCF) (+ instanced shadow casters), **Hemisphere sky/horizon/ground IBL + Fresnel specular sky reflection** (`kMesh3DPS`, driven by `Skybox3D` or neutral studio sky defaults), **true inverted-hull back-face toon outline pass** (`D3D11_CULL_FRONT` + normal extrusion + customizable ink color), **auto-mipmaps + 16× anisotropic filtering**, **Cook-Torrance GGX PBR v2/v3** (`emit_mesh_3d_pbr_v3`/`GeaiMesh3DMaterialExt`: `GEAI_SHADING_FOLIAGE` (3) GPU wind sway + subsurface translucency, `GEAI_SHADING_TERRAIN_SPLAT` (4) single-pass triplanar height/slope rock/grass/snow splatting), 8 built-in primitives (`CUBE`–`WEDGE`), `update_mesh_3d`, **GPU instancing** (`emit_mesh_3d_instanced`), standalone `set_directional_light_3d`, **hardware GPU skinning (Skinned PBR v2)**, glTF 2.0/GLB multi-mesh & animation loader, `.obj`/`.mtl`, **`ddx`/`ddy` SSAO**, **height + exponential atmospheric fog**, **upgraded 3-wave horizontal Gerstner water** (Schlick Fresnel sky reflection, sun specular glint, backlit crest glow, animated wave-crest foam), oriented **3D decals** (`emit_decal_3d_ex`), **3D ribbon trails** (`emit_trail_3d`), extended billboards (`emit_billboard_3d_ex`), **64 dynamic 3D point lights** + **16 GGX spot lights**, **GPU timestamp timing**, and headless PNG / SoM / **1×3 multi-cam** capture.
- **CLI-First Agent Command Processor (`geai_agent.exe`, 41 Commands)** + **Persistent JSON-RPC `daemon`** + **Interactive Studio (`geai_studio.exe`)**.

<details>
<summary><strong>Full CLI Commands (41), ABI v5.6 Highlights & 83 Engine Headers</strong></summary>

#### `geai_agent.exe` Commands (41)
- **Authoring & Generators:** `capabilities`, `daemon`, `style-init`, `new-game`, `build-game`, `scaffold`, `asset-gen`, `asset-gen-3d` (`--mesh-json` / `--preview-out`), `sfx-gen`, `asset-cook`, `asset-cook-3d`, `asset-verify`, `package`
- **Visual Labs (Look-Dev):** `vfx-init`, `vfx-validate`, `vfx-preview`, `mat-init`, `mat-validate`, `mat-preview`, `fx-init`, `fx-validate`, `fx-preview`
- **Scene, Level & Conflict Gates:** `scene-validate`, `scene-patch`, `level-validate`, `level3d-validate`, `level3d-preview`, `level3d-patch`, `input-validate`, `verify-conflicts`
- **Simulation, Vision-QA & Profiling:** `module-run` (`--trace-out`), `audit-visual`, `test-scenario`, `playtest-bot`, `qa-gate`, `context-dump`, `diff-png`, `inspect-dll`, `benchmark` (`--trace-out`), `render-3d-demo`, `check-shader`

#### Embeddable Header-Only C++20 Libraries (`engine/include/geai/`)
- **Physics & Spatial:** `physics3d.hpp`, `physics_advanced.hpp` (OBB SAT, heightmap, CCD), `character_joints.hpp`, `vehicle.hpp`, `spatial.hpp` (`Quadtree2D`, `Bvh3D`)
- **3D World, Visual Labs & Assets:** `gltf.hpp`, `terrain.hpp`, `level_3d.hpp`, `procedural_mesh_3d.hpp`, `vfx_lab.hpp`, `material_lab.hpp`, `postfx_lab.hpp`, `splines_triggers.hpp`, `atmosphere.hpp`, `procgen.hpp`, `world_streaming.hpp`, `destruction_acoustics.hpp`
- **Animation & IK:** `anim.hpp`, `skeleton.hpp`, `ik_solver.hpp` (2-bone, FABRIK), `motion_matching.hpp`
- **Game AI & Gameplay:** `nav.hpp`, `navmesh_3d.hpp` (portal A\*, funnel, RVO), `behavior_ai.hpp`, `ai_tactical.hpp` (GOAP, EQS), `combat_frames.hpp`, `rpg_systems.hpp`, `crafting_economy.hpp`
- **Audio, UI, Netcode & Infra:** `audio_dsp.hpp`, `audio_3d.hpp`, `wav_loader.hpp`, `camera_i18n.hpp`, `ui.hpp`, `ui_layout.hpp`, `save.hpp`, `net.hpp`, `netcode.hpp` (rollback), `udp_transport.hpp`, `pak_archive.hpp`, `platform_hal.hpp`, `resource_cache.hpp`, `prefab.hpp`, `render_graph.hpp`, `reflection.hpp`, `analytics.hpp`, `trace_export.hpp`

</details>

---

## Polyglot SDKs & Vectorized RL

Virtual Engine exposes a pure C11 ABI (`geai.dll` / `engine_api.h`) and JSON-RPC `daemon` client with zero-dependency wrappers (updated with `level3d-validate`/`preview`/`patch`, `--trace-out`, and `asset-gen-3d --mesh-json --preview-out`):

- **Python (`examples/python/`)**: [`geai.py`](examples/python/geai.py) (`Game`, `AgentClient` with full `module_run()` parity for `window`/`context_window`/`record_inputs`/`replay_inputs`/`export_wav`, `DaemonClient`), [`geai_gym.py`](examples/python/geai_gym.py) (Gymnasium-style vectorized RL env backed by multi-threaded `geai_game_step_batch()`), and [`benchmark_rl.py`](examples/python/benchmark_rl.py) (**70,000+ ticks/sec**).
- **TypeScript / Node / Bun (`examples/typescript/`)**: [`geai.ts`](examples/typescript/geai.ts) (`GeaiClient`, `GeaiDaemonClient`).
- **C# / .NET (`examples/csharp/`)**: Native P/Invoke wrapper (`GeaiNative.cs`) + zero-dependency CLI/JSON-RPC client ([`GeaiAgentClient.cs`](examples/csharp/GeaiAgentClient.cs)).

---

## Documentation & Agent Integration

- **[.agents/skills/virtual-engine/SKILL.md](.agents/skills/virtual-engine/SKILL.md)** — Drop-in Agent Skill for Claude Code, Codex, Cursor, Gemini CLI, Antigravity & Agensi.io.
- **[AGENTS.md](AGENTS.md)** — Complete **15–40 Sub-Agent Parallel Swarm Protocol** & CLI/ABI v5.6 contract.
- **[AI_CONTEXT.md](AI_CONTEXT.md)** — Compact single-file architecture reference for low-token LLM onboarding.
- **[docs/VS2022_SETUP.md](docs/VS2022_SETUP.md)** — Visual Studio 2022 F5 launch setup & portable release packaging (`tools/package_release.ps1`).

---

## Guarantees & License

- **Strict C++20 / C11**: `/W4 /WX /permissive- /fp:precise` — **0 warnings**, **0 memory leaks** (verified via MSVC Debug CRT leak detection), **0 third-party dependencies**.
- **CI Verified**: **120 Debug + 120 Release = 240 CTests GREEN** (including `test_abi_v56`) across `Debug`, `Debug-ASan`, `Release`, and `Release-AVX2` on GitHub Actions (plus `playtest-bot --ticks 120 --visual-audit` smoke & golden PNG parity).
- **Bit-Exact Determinism**: Verified across presets, snapshot/restore, and input replay.
- **License**: [MIT License](LICENSE) — Copyright (c) 2026 Eren Vatansevdim.
