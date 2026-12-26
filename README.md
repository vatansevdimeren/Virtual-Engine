# Virtual Engine (`GameEngineForAI` v6.1.0 — Full AAA Engine)

[![CI](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **zero-dependency, bare-metal C++20 AI-First Game Engine** built for **15–40 parallel AI coding agents** (Claude Code, Gemini CLI, Antigravity, Cursor, Codex) **and** standalone AI-directed game creation — with **zero MCP servers required** and **zero third-party libraries**.

![Neon Crypt 2.5D — DirectX 11 HDR Bloom + Dynamic Lights + 7-System Hot-Reloadable DLL](docs/media/neon_crypt_dx11_strip.png)
![Cyber Arena 3D — DirectX 11 3D Meshes + Dynamic 3D Point Lights + Soft Shadows + HDR Bloom](docs/media/cyber_arena_dx11_strip.png)
![Apex Horizon 3D — DirectX 11 Procedural Terrain + Directional Shadows + Skybox + PBR + GPU Instancing + 3D Billboards](docs/media/apex_horizon_dx11_strip.png)

---

## Key Capabilities

- **Bare-Metal C++20 Core (`geai_core`)**: `VirtualAlloc`/`mmap` virtual memory, `LinearArena` (peak & allocation tracking), `FrameStackAllocator`, `PoolAllocator`, `MemoryTracker` JSON telemetry, cache-line-aligned lock-free Vyukov `JobSystem`, contiguous SoA ECS with `memcpy` snapshots, deterministic AVX2/scalar 2D physics, strict JSON + RFC 6902 patch, 44.1 kHz procedural stereo spatial chiptune synthesizer + WAV writer.
- **Universal All-Genre Engine Pillars (60+ Zero-Dependency C++20 Headers, Deterministic, DLL-Ready)**:
  - **Physics, Characters, Vehicles & Spatial (`physics3d.hpp`, `physics_advanced.hpp`, `character_joints.hpp`, `vehicle.hpp`, `spatial.hpp`)**: 3D AABB/Sphere/Capsule/Raycast, 15-axis **OBB SAT**, triangle/heightmap mesh colliders, swept **Continuous Collision Detection (CCD)**, `CharacterController3D` (slope limit, coyote time, jump buffer, step-up, wall-slide), `DistanceJoint`/`SpringDamperJoint`/`VerletChain` cloth & ropes, 4-wheel `VehicleBody` (suspension, Ackermann steer, drift, 6-speed gearbox, nitro), `Quadtree2D` & `Bvh3D` broadphase/raycast.
  - **3D Assets, Terrain, Splines & Atmosphere (`gltf.hpp`, `terrain.hpp`, `splines_triggers.hpp`, `atmosphere.hpp`, `procgen.hpp`)**: Zero-dep **glTF 2.0 / `.glb`** binary mesh loader, procedural fBm heightmap `TerrainGrid` with slope/altitude biomes & prop scatter, Catmull-Rom/Bezier `Spline3D` + `TriggerWorld`, 24h `AtmosphereController` (sun arc + 7 weather presets), BSP dungeons & cellular caves.
  - **Animation, Skeletal Skinning & 3D IK (`anim.hpp`, `skeleton.hpp`, `ik_solver.hpp`)**: 14 easing curves, 64-bone `Skeleton` + `Quat` SLERP + crossfade blending + CPU Linear-Blend Skinning, analytic 2-bone IK (foot-planting/elbows), `FabrikChain`, and `solve_look_at_rotation`.
  - **Game AI, Combat, RPG & Economy (`nav.hpp`, `behavior_ai.hpp`, `combat_frames.hpp`, `rpg_systems.hpp`, `crafting_economy.hpp`)**: A\* & Flow-Fields, typed `Blackboard`, `BehaviorTree`, `UtilityScorer`, Boids steering, frame-exact `MoveRunner` (Startup/Active/Recovery/Parry/I-Frames + 32-tick `InputBuffer`), branching JSON `DialogueTree`, `QuestLog`, pity-timer `LootTable`, `StatSheet` buffs/DoTs, slot/weight `Inventory`, atomic `CraftingBook`, and DAG `SkillTree`.
  - **Audio DSP, External WAV, HD UI, Netcode, Pak & HAL (`audio_dsp.hpp`, `wav_loader.hpp`, `camera_i18n.hpp`, `ui.hpp`, `ui_layout.hpp`, `save.hpp`, `netcode.hpp`, `udp_transport.hpp`, `pak_archive.hpp`, `platform_hal.hpp`, `analytics.hpp`)**: Biquad filters, stereo `SchroederReverb`, `PingPongDelay`, ADSR FM synth, RIFF `.wav` loader + 16-voice `SampleMixer`, Cinemachine `CameraRig2D/3D`, `LocaleTable` (i18n), Chrome-trace `FrameProfiler`, thermal PNG `Heatmap2D`, Flex/Grid `ui_layout.hpp` widgets (9-slice, button, slider, checkbox, scroll list), binary `SaveHeader`, deterministic `RollbackSession` + `SnapshotInterpolator`, WinSock2 non-blocking `UdpSocket` + CRC32 framing, `.gpak` binary archive packer, and Cross-Platform PAL (`platform_hal.hpp`).
- **Hot-Reloadable Multi-DLL Gameplay Architecture (`geai_module`, ABI v4.3)**: Load multiple independent C++20 gameplay DLLs via `MultiModuleOrchestrator`, atomic shadow-copy hot-reload, deterministic Event Bus, full snapshot rollback, runtime texture/PNG/OBJ/GLB/procedural 3D mesh & WAV loading, `.gpak` VFS mounting (`--pak`), live 3D audio + WASAPI Schroeder Reverb DSP, 2D shadow occluders, 3D skybox/PBR/skinned mesh/decal/water/billboard emission, `GeaiArtStyle`, and static **Multi-Agent Conflict & Ownership Checker** (`verify-conflicts`).
- **Zero-Dependency DirectX 11 GPU Renderer (`geai_gpu` v6.1)**:
  - **2D / 2.5D**: Instanced textured quads, 64 dynamic point lights, real-time 2D shadow occluders, **4× SSAA HD Vector/SDF Art** (`vector_art.hpp`, `--vector-json`), **HD Anti-Aliased TrueType `Consolas` Font Atlas**, **GPU FXAA**, and multi-pass `R16G16B16A16_FLOAT` HDR + 9-tap Gaussian Bloom + ACES tonemapping + hot-reloadable HLSL.
  - **3D**: **1024×1024 `D32_FLOAT` Directional Shadow Mapping (3×3 PCF soft shadows + Skinned Mesh Shadows)**, **Procedural 3D Skybox**, **Cook-Torrance GGX PBR** with Normal Map + ORM (AO/Roughness/Metallic) + **Emissive Maps**, **Procedural IBL / Split-Sum Fresnel**, **Depth-Reconstructed SSAO + Cinematic Color Grading**, **Hardware GPU Skinning**, **Frustum Culling**, **Hardware GPU Instancing** (`draw_3d_mesh_instanced`), **Projected 3D Decals**, **Animated Gerstner Water**, **3D Camera-Facing Billboard Particles**, cube/plane/sphere/cylinder + `.obj` + full `.glb` (PBR/skins/animations) + procedural mesh upload, **64 dynamic 3D point lights**, `Fog3D`, and **Headless Offscreen PNG + Keyframe Contact Strip** capture (default **1280×720 HD** in `--window` mode).
- **CLI-First Agent Command Processor (`geai_agent.exe`, 26 Commands, Zero MCP)**:
  - **Discovery, Authoring & Packaging**: `capabilities` | `daemon` (persistent JSON-RPC) | `style-init` | `new-game --template topdown|platformer|fps3d|racing3d` | `scaffold` | `asset-gen` (HD vector & procedural) | `asset-cook` (auto BG removal, crop, resize) | `asset-cook-3d` (`.glb` PBR/skin/anim extractor) | `asset-verify` | **`package`** (`.gpak` asset packer + standalone playable game bundle)
  - **Scene, Level & Input Gates**: `scene-validate` | `scene-patch` (atomic RFC 6902) | `level-validate` (autotile + reachability) | `input-validate` | `verify-conflicts`
  - **Simulation, Vision-QA & Master Gatekeeper**: `module-run [--style ...] [--pak ...] [--context-window] [--window]` | `audit-visual` (anti-slop 0–100 score) | `test-scenario` | `playtest-bot` (autonomous explorer/combat/speedrunner QA bot) | **`qa-gate`** (all-in-one conflict + determinism + scenario + visual anti-slop verdict) | `context-dump` | `diff-png` | `inspect-dll` | `benchmark` | `render-3d-demo` | `check-shader`
- **Interactive AI Game Studio (`geai_studio.exe`)**: Built-in WinHTTP LLM client (Anthropic, OpenAI, Gemini, local Ollama), interactive Q&A interview, strict `geai.blueprint/1` compiler, automated snapshot-search playtester, F4 visual level editor, F9 undo, and single-file standalone `.exe` game exporter (`geai_studio export`).
- **Polyglot Bindings (`geai.dll`, `engine_api.h`)**: Pure C11 ABI (`GeaiWorld` + `GeaiGame` with hot-reload, levels, variables, stereo PCM audio, JSON observation, RGB24 rendering, snapshots, playtest) with ready-to-use wrappers for **Python** (`examples/python/`, 64-env RL benchmark), **TypeScript/Node/Bun** (`examples/typescript/`), and **C#/.NET** (`examples/csharp/`).

---

## Quick Start (Windows / Visual Studio 2022)

```powershell
# Configure, build, and run all 103 CTests (Debug, Release, or Release-AVX2)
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

See [AGENTS.md](AGENTS.md) for the **15–40 Sub-Agent Parallel Swarm Protocol** and [docs/VS2022_SETUP.md](docs/VS2022_SETUP.md) for Visual Studio 2022 F5 launch setup.

---

## Guarantees & License

- **Strict C++20 / C11**: `/W4 /WX /permissive- /fp:precise` — **0 warnings**, **0 memory leaks** (enforced via MSVC Debug CRT leak detection in CTest), **0 third-party dependencies**.
- **Bit-Exact Determinism**: Verified across Debug, Release, and Release-AVX2 presets and across snapshot/restore & input replay.
- **License**: [MIT License](LICENSE) — Copyright (c) 2026 Eren Vatansevdim.
