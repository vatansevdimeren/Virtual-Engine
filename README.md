# Virtual Engine (`GameEngineForAI` v8.1.0 — ABI v4.9)

[![CI](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **zero-dependency, bare-metal C++20 AI-First Game Engine** built for **15–40 parallel AI coding agents** (Claude Code, Gemini CLI, Antigravity, Cursor, Codex) **and** standalone AI-directed game creation — with **zero MCP servers required** and **zero third-party libraries**.

![Neon Crypt 2.5D — DirectX 11 HDR Bloom + Dynamic Lights + 7-System Hot-Reloadable DLL](docs/media/neon_crypt_dx11_strip.png)
![Cyber Arena 3D — DirectX 11 3D Meshes + Dynamic 3D Point Lights + Soft Shadows + HDR Bloom](docs/media/cyber_arena_dx11_strip.png)
![Apex Horizon 3D — DirectX 11 Procedural Terrain + Directional Shadows + Skybox + PBR + GPU Instancing + 3D Billboards](docs/media/apex_horizon_dx11_strip.png)

---

## Key Capabilities

### Wired Runtime Systems (Host-Executed via `geai_agent`, DX11, WASAPI & ABI v4.9)

- **Bare-Metal C++20 Core (`geai_core`)**: `VirtualAlloc`/`mmap` virtual memory, `LinearArena` (peak & allocation tracking), `FrameStackAllocator`, `PoolAllocator`, `MemoryTracker` JSON telemetry, cache-line-aligned lock-free Vyukov `JobSystem`, contiguous SoA ECS with `memcpy` snapshots, deterministic AVX2/scalar 2D physics, strict JSON + RFC 6902 patch, 44.1 kHz procedural stereo spatial chiptune synthesizer + WAV writer.
- **Hot-Reloadable Multi-DLL Gameplay Runtime (`geai_module`, ABI v4.9)**: Load multiple independent C++20 gameplay DLLs via `MultiModuleOrchestrator`, atomic shadow-copy hot-reload, deterministic Event Bus, full snapshot rollback, static **Multi-Agent Conflict & Ownership Checker** (`verify-conflicts`), and full append-only runtime callbacks:
  - **Input, Window, Voices & Sandboxed Saves (ABI v4.5)**: Full 256-key `GeaiInputState` (edge detection, raw mouse deltas, dual-stick/trigger gamepad, UTF-32 `WM_CHAR`), `GeaiWindowInfo`, cursor lock / title / fullscreen / VSync / quit control, multi-bus WAV voice handles (`play_wav_voice`, `stop_wav_voice`, `update_wav_voice_3d`, `set_audio_bus_volume`), and traversal-proof atomic `save_write`/`save_read`.
  - **Live 3D Physics, Immediate UI, InputMap, Gizmos & Semantic Telemetry (ABI v4.6)**: Host-managed 3D AABB/raycast/sphere-overlap queries (`physics_3d_*`), interactive immediate-mode `ui_button`/`ui_slider`, declarative `input_map.json` runtime (`load_input_map`/`is_action_down`), 2D/3D wireframe gizmos (`emit_line_3d`, `emit_sphere_wire_3d`, `emit_line_2d`), PBR v2 (`emit_mesh_3d_pbr_v2` with emissive maps, alpha mask/blend, double-sided), and `report_entity_meta` for Set-of-Mark AI-Vision inspection.
  - **Dynamic 3D Physics, Skinned PBR v2, 3D Picking & NavMesh (ABI v4.7–v4.9)**: Dynamic rigid-body boxes/spheres (`physics_3d_add_dynamic_box`, `physics_3d_add_sphere`, `physics_3d_step`, `physics_3d_get_body_pos`, `physics_3d_set_body_vel`, `physics_3d_remove_body`), hardware GPU-skinned PBR v2 (`emit_mesh_3d_skinned_pbr_v2`), screen-to-ray 3D picking (`camera_screen_to_ray_3d`), and live 3D NavMesh pathfinding (`nav_3d_clear`, `nav_3d_add_poly`, `nav_3d_find_path`).
  - **Assets, VFS & Live Audio (ABI v4.1–v4.4)**: Runtime RGBA8/PNG textures, `.obj`/`.glb` (full PBR/skin/keyframe animation via `load_glb_scene`/`sample_glb_animation`), procedural 3D meshes, `.gpak` VFS mounting (`--pak`), live 3D spatial WAV + WASAPI `SchroederReverb` DSP, and `GeaiArtStyle`.
- **Zero-Dependency DirectX 11 GPU Renderer (`geai_gpu` v8.1)**:
  - **2D / 2.5D**: Instanced textured quads, 64 dynamic point lights, real-time 2D shadow occluders, **4× SSAA HD Vector/SDF Art** (`vector_art.hpp`, `--vector-json`), **HD Anti-Aliased TrueType `Consolas` Font Atlas**, **GPU FXAA**, and multi-pass `R16G16B16A16_FLOAT` HDR + 9-tap Gaussian Bloom + ACES tonemapping + hot-reloadable HLSL.
  - **3D**: **2048×2048 `D32_FLOAT` Directional Shadow Mapping (3×3 PCF soft shadows + Skinned Mesh Shadows)**, **Procedural 3D Skybox & Equirectangular HDRI**, **Cook-Torrance GGX PBR v2** (Normal, ORM, Emissive maps, Alpha Mask/Blend, Double-Sided), **Auto-Mipmaps + 16× Anisotropic Filtering**, **Back-to-Front Alpha Sorting**, **GPU Timing Queries**, **Procedural IBL / Split-Sum Fresnel**, **Depth-Reconstructed SSAO + Cinematic Color Grading**, **Hardware GPU Skinning (including Skinned PBR v2)**, **Frustum Culling**, **Hardware GPU Instancing**, **Projected 3D Decals**, **Animated Gerstner Water**, **3D Camera-Facing Billboard Particles**, **64 dynamic 3D point lights**, `Fog3D`, and **Headless Offscreen PNG + Keyframe Contact Strip + Set-of-Mark (`--som`) + 2×2 Multi-Camera (`--multi-cam`)** capture (default **1280×720 HD** in `--window` mode).
- **CLI-First Agent Command Processor (`geai_agent.exe`, 29 Commands, Zero MCP)**:
  - **Discovery, Authoring & Procedural Generators**: `capabilities` | `daemon` (persistent JSON-RPC with full 256-key/gamepad/multi-cam/debug-view session REPL) | `style-init` | `new-game --template topdown|platformer|fps3d|racing3d` (ABI v4.9 + standalone `CMakeLists.txt` + `input_map.json`) | **`build-game`** (one-command game DLL build) | `scaffold` | `asset-gen` (HD vector & 2D procedural) | **`asset-gen-3d`** (procedural `.glb` 3D meshes) | **`sfx-gen`** (procedural `.wav` SFX) | `asset-cook` | `asset-cook-3d` | `asset-verify` | `package` (`.gpak` + standalone bundle)
  - **Scene, Level & Input Gates**: `scene-validate` | `scene-patch` (atomic RFC 6902) | `level-validate` (autotile + reachability) | `input-validate` | `verify-conflicts`
  - **Simulation, Vision-QA & Master Gatekeeper**: `module-run [--style ...] [--pak ...] [--som --som-json ...] [--multi-cam] [--context-window] [--window]` | `audit-visual` (anti-slop 0–100 score) | `test-scenario` | `playtest-bot [--visual-audit]` | **`qa-gate`** (conflicts + determinism + scenario + anti-slop verdict) | `context-dump` | `diff-png` | `inspect-dll` | `benchmark` | `render-3d-demo` | `check-shader`
- **Interactive AI Game Studio (`geai_studio.exe`) & Polyglot C11 Bindings (`geai.dll`)**: Built-in WinHTTP LLM client, `geai.blueprint/1` compiler, F4 visual level editor, standalone `.exe` exporter, plus pure C11 ABI (`engine_api.h`) with **Python** (`examples/python/` including `geai_gym.py`), **TypeScript/Node/Bun** (`examples/typescript/`), and **C#/.NET** (`examples/csharp/`) wrappers.

### Header-Only C++20 Engine Libraries (Embeddable Directly in Gameplay DLLs)

Standalone, deterministic, zero-dependency C++20 headers under `engine/include/geai/` tested individually via CTest and ready to `#include` in any gameplay DLL (not automatically ticked by the host unless invoked by a module):

- **Physics, Characters, Vehicles & Spatial**: `physics3d.hpp`, `physics_advanced.hpp` (15-axis OBB SAT, triangle/heightmap colliders, swept CCD), `character_joints.hpp` (`CharacterController3D`, `VerletChain`), `vehicle.hpp` (4-wheel suspension/drift/gearbox), `spatial.hpp` (`Quadtree2D`, `Bvh3D`).
- **3D Assets, Terrain, Splines, Streaming & Atmosphere**: `gltf.hpp`, `terrain.hpp`, `splines_triggers.hpp`, `atmosphere.hpp`, `procgen.hpp`, `world_streaming.hpp`, `destruction_acoustics.hpp`.
- **Animation, Skeletal Skinning, IK & Motion Matching**: `anim.hpp`, `skeleton.hpp`, `ik_solver.hpp` (2-bone IK, FABRIK, look-at), `motion_matching.hpp` (2D blend spaces, root motion, active ragdoll).
- **Game AI, Navigation, Combat, RPG & Economy**: `nav.hpp`, `navmesh_3d.hpp` (portal A\*, funnel, RVO crowd), `behavior_ai.hpp` (Blackboard, BehaviorTree, Utility, Boids), `ai_tactical.hpp` (GOAP, EQS, perception), `combat_frames.hpp`, `rpg_systems.hpp`, `crafting_economy.hpp`.
- **Audio DSP, UI Layout, Netcode, Reflection & Infra**: `audio_dsp.hpp`, `audio_3d.hpp`, `wav_loader.hpp`, `camera_i18n.hpp`, `ui.hpp`, `ui_layout.hpp`, `save.hpp`, `net.hpp`, `netcode.hpp` (rollback & interpolation), `udp_transport.hpp`, `pak_archive.hpp`, `platform_hal.hpp`, `resource_cache.hpp`, `prefab.hpp`, `render_graph.hpp`, `reflection.hpp`, `analytics.hpp`.

---

## Quick Start (Windows / Visual Studio 2022)

```powershell
# Configure, build, and run all 109 CTests (Debug, Release, or Release-AVX2)
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release && cmake --build --preset release && ctest --preset release --output-on-failure'
```

### Play the Showcase Games (60 FPS DirectX 11 + Spatial Audio + Live Hot-Reload)

```powershell
# 2.5D Action-Roguelike (7-system modular DLL + HDR Bloom shader + spatial SFX + Live Context Window)
.\build\release\geai_agent.exe module-run build\release\neon_crypt.dll --shader games\neon_crypt\shaders\neon_crypt.hlsl --context-window --window

# 3D Action Arena (3D meshes + dynamic 3D point lights + fog + HDR Bloom)
.\build\release\geai_agent.exe module-run build\release\cyber_arena.dll --window

# 3D Open-Canyon Rover Showcase (Procedural Terrain + Directional Shadows + Skybox + PBR + GPU Instancing + Water + Decals)
.\build\release\geai_agent.exe module-run build\release\apex_horizon.dll --window

# Play any of the 7 declarative blueprint games (no AI required)
.\build\release\geai_studio.exe play games\golden_hills.json
```

Controls in `geai_agent --window`: **WASD / Arrows** move, **Mouse + LMB / Space** aim & fire, **RMB / Shift** dash, **F1** telemetry overlay, **F2** interactive **Engine Context Window** (Pause/Step/Snapshot/Restore/Hot-Reload/Bloom/Volume), **F3** debug hitboxes, **F12** PNG screenshot, **M / + / -** mute & volume, **Esc** quit (XInput gamepads supported).

![Live Interactive Engine Context Window (F2)](docs/media/neon_crypt_context_window.png)

### Package a Portable Zero-Dependency Windows Release

```powershell
powershell -ExecutionPolicy Bypass -File tools\package_release.ps1
```

See [AGENTS.md](AGENTS.md) for the **15–40 Sub-Agent Parallel Swarm Protocol**, [.agents/skills/virtual-engine/SKILL.md](.agents/skills/virtual-engine/SKILL.md) for the portable **AI Agent Skill** (Claude Code, Codex, Antigravity, Cursor, Gemini CLI), and [docs/VS2022_SETUP.md](docs/VS2022_SETUP.md) for Visual Studio 2022 F5 launch setup.

---

## Guarantees & License

- **Strict C++20 / C11**: `/W4 /WX /permissive- /fp:precise` — **0 warnings**, **0 memory leaks** (enforced via MSVC Debug CRT leak detection in CTest), **0 third-party dependencies**.
- **Bit-Exact Determinism**: Verified across Debug, Release, and Release-AVX2 presets and across snapshot/restore & input replay.
- **License**: [MIT License](LICENSE) — Copyright (c) 2026 Eren Vatansevdim.
