# Virtual Engine (`GameEngineForAI` v1.3.0)

[![CI](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/vatansevdimeren/Virtual-Engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **zero-dependency, bare-metal C++20 AI-First Game Engine** built for **15–40 parallel AI coding agents** (Claude Code, Gemini CLI, Antigravity, Cursor, Codex) **and** standalone AI-directed game creation — with **zero MCP servers required** and **zero third-party libraries**.

![Neon Crypt 2.5D — DirectX 11 HDR Bloom + Dynamic Lights + 7-System Hot-Reloadable DLL](docs/media/neon_crypt_dx11_strip.png)
![Cyber Arena 3D — DirectX 11 3D Meshes + Dynamic 3D Point Lights + Fog + HDR Bloom](docs/media/cyber_arena_dx11_strip.png)

---

## Key Capabilities

- **Bare-Metal C++20 Core (`geai_core`)**: `VirtualAlloc`/`mmap` virtual memory, `LinearArena` (peak & allocation tracking), `FrameStackAllocator`, `PoolAllocator`, `MemoryTracker` JSON telemetry, cache-line-aligned lock-free Vyukov `JobSystem`, contiguous SoA ECS with `memcpy` snapshots, deterministic AVX2/scalar 2D physics, strict JSON + RFC 6902 patch, 44.1 kHz procedural stereo spatial chiptune synthesizer + WAV writer.
- **Universal All-Genre Engine Pillars (Header-Only, Zero-Heap, DLL-Ready)**:
  - **3D Physics (`physics3d.hpp`)**: `Vec3`/`Quat`/`AABB3`/`Sphere`/`Capsule`, `PhysicsWorld3D` in `LinearArena`, raycast, `move_and_slide` FPS/3D platformer controller.
  - **Navigation (`nav.hpp`)**: `NavGrid`, zero-heap A\* + Bresenham LOS smoothing, Dijkstra **Flow Fields** (1,000+ RTS/horde units), separation steering.
  - **Procedural World Gen (`procgen.hpp`)**: Value/Gradient/Worley 2D noise + FBM, `Tilemap` + 4-bit autotile, **BSP Dungeon** rooms & corridors, **Cellular Automata** caves, weighted loot tables.
  - **Animation & UI (`anim.hpp`, `ui.hpp`)**: 14 easing curves, `TweenBank<N>`, `SpriteAnimPlayer`, hitstop `StateMachine`, and zero-heap Immediate-Mode GPU UI widgets (`Panel`, `Button`, `Slider`, `Checkbox`, `ProgressBar`, `SlotGrid`).
  - **Particles, Save/Load & Rollback Netcode (`particles.hpp`, `save.hpp`, `net.hpp`)**: 64-byte aligned SoA `StaticParticlePool<N>`, little-endian chunked binary `SaveHeader` + FNV-1a checksum + atomic file I/O, and GGPO-style deterministic `RollbackSession` + `LoopbackNetwork` simulator.
- **Hot-Reloadable Multi-DLL Gameplay Architecture (`geai_module`, ABI v4)**: Load multiple independent C++20 gameplay DLLs via `MultiModuleOrchestrator`, atomic shadow-copy hot-reload (rolls back automatically on corrupt/failing DLLs), deterministic inter-DLL Event Bus (`publish_event`/`poll_events`), full `save_all_snapshots`/`restore_all_snapshots` rollback, and static/runtime **Multi-Agent Conflict & Ownership Checker** (`verify-conflicts` catching Write-Write, Read-Write, cycles, cross-phase hazards, path traversal, and missing owned files).
- **Zero-Dependency DirectX 11 GPU Renderer (`geai_gpu`)**:
  - **2D / 2.5D**: Instanced textured quads, Alpha & Additive blending, up to 64 dynamic colored point lights, 2D ray-tested shadow occluders, procedural `SpriteAtlasBuilder`, WIC PNG loader, GPU 5×9 bitmap text HUD, and **multi-pass `R16G16B16A16_FLOAT` HDR + 9-tap separable Gaussian Bloom + ACES tonemapping** with hot-reloadable `ps_5_0` post-process HLSL shaders.
  - **3D**: Per-draw `Mat4` transforms, procedural cube/plane/sphere/cylinder + UV `.obj` mesh loader, up to 8 dynamic 3D point lights, `Fog3D`, 3D wireframe debug boxes, and **Headless Offscreen PNG + Keyframe Contact Strip** capture (Hardware GPU with automatic WARP fallback) for automated Vision-QA.
- **CLI-First Agent Command Processor (`geai_agent.exe`)**: Designed for any AI agent or developer with **no MCP and no extra API key**:
  - `verify-conflicts <dir> [--check-files] [--repo-root <dir>] [--mermaid]`
  - `module-run <dll> [dll2 ...] [--ticks N] [--frames K] [--debug] [--context-window] [--shader file.hlsl] [--verify-determinism] [--verify-snapshot] [--fuzz-ticks N --seed S] [--record-inputs file.bin] [--replay-inputs file.bin] [--export-wav file.wav] [--profile] [--window]`
  - `context-dump <dll> [dll2 ...] [--ticks 60]` (compact low-token live context snapshot JSON)
  - `diff-png <a.png> <b.png> [--out diff.png] [--threshold T]`
  - `inspect-dll <dll_path>` | `benchmark <dll_path> [--ticks 3600]`
  - `scaffold <game_dir> <system_name> --phase <phase> --owner <agent> [--3d] [--with-shader]`
  - `render-3d-demo [--out demo3d.png] [--obj mesh.obj]` | `check-shader <file.hlsl>`
- **Interactive AI Game Studio (`geai_studio.exe`)**: Built-in WinHTTP LLM client (Anthropic, OpenAI, Gemini, local Ollama), interactive Q&A interview, strict `geai.blueprint/1` compiler, automated snapshot-search playtester, F4 visual level editor, F9 undo, and single-file standalone `.exe` game exporter (`geai_studio export`).
- **Polyglot Bindings (`geai.dll`, `engine_api.h`)**: Pure C11 ABI (`GeaiWorld` + `GeaiGame` with hot-reload, levels, variables, stereo PCM audio, JSON observation, RGB24 rendering, snapshots, playtest) with ready-to-use wrappers for **Python** (`examples/python/`, 64-env RL benchmark), **TypeScript/Node/Bun** (`examples/typescript/`), and **C#/.NET** (`examples/csharp/`).

---

## Quick Start (Windows / Visual Studio 2022)

```powershell
# Configure, build, and run all 50 CTests (Debug, Release, or Release-AVX2)
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release && cmake --build --preset release && ctest --preset release --output-on-failure'
```

### Play the v1.0 Showcase Games (60 FPS DirectX 11 + Spatial Audio + Live Hot-Reload)

```powershell
# 2.5D Action-Roguelike (7-system modular DLL + HDR Bloom shader + spatial SFX + Live Context Window)
.\build\release\geai_agent.exe module-run build\release\neon_crypt.dll --shader games\neon_crypt\shaders\neon_crypt.hlsl --context-window --window

# 3D Action Arena (3D meshes + 6 dynamic 3D point lights + fog + HDR Bloom)
.\build\release\geai_agent.exe module-run build\release\cyber_arena.dll --window

# Play any of the 7 declarative blueprint games (no AI required)
.\build\release\geai_studio.exe play games\altin_tepeler.json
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
