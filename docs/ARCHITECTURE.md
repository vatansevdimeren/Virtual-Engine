# GameEngineForAI — Technical Architecture

## High-Level System Overview

```mermaid
flowchart TD
    subgraph Agents["AI Coding Agents (Zero MCP, Zero Extra API Keys)"]
        CLI_Agents["Claude Code / Gemini CLI / Antigravity / Cursor / Codex"]
        Studio_AI["Built-in WinHTTP AI Director (Optional: geai_studio)"]
    end

    subgraph Gate["Agent Command Processor & Swarm Gatekeeper"]
        AgentCLI["geai_agent.exe (verify-conflicts, module-run, diff-png, benchmark, scaffold)"]
        Conflict["Conflict Checker (Write-Write, Read-Write, DAG Cycles, File Ownership)"]
        Orchestrator["MultiModuleOrchestrator (ABI v4, Atomic Hot-Reload, Event Bus, Snapshots)"]
    end

    subgraph Games["Hot-Reloadable Gameplay DLLs & Blueprints"]
        DLL1["neon_crypt.dll (7 Modular Systems + HLSL)"]
        DLL2["cyber_arena.dll (3 Modular 3D Systems)"]
        BP["geai.blueprint/1 JSON Games (7 Built-in)"]
    end

    subgraph Engine["Bare-Metal C++20 Engine Layers"]
        Core["geai_core (VirtualAlloc Arenas, SoA ECS, Lock-Free JobSystem, SIMD 2D Physics, Spatial Audio)"]
        GPU["geai_gpu (DirectX 11: 2D Shadows/Sprites, 3D Meshes/Fog/Lights, HDR Bloom, Headless PNG)"]
        Platform["geai_platform (Win32 Window, XInput Gamepad, WASAPI Audio, WIC Picture)"]
        CABI["geai.dll Pure C11 ABI (Python / TypeScript / C#)"]
    end

    CLI_Agents --> AgentCLI
    Studio_AI --> BP
    AgentCLI --> Conflict
    AgentCLI --> Orchestrator
    Orchestrator --> DLL1
    Orchestrator --> DLL2
    DLL1 --> GPU
    DLL2 --> GPU
    Orchestrator --> Core
    GPU --> Core
    Platform --> Core
    BP --> Core
    CABI --> Core
```

## Core Design Pillars

### 1. Bare-Metal Memory & Determinism (`geai_core`)
- **Zero-heap hot loops:** World state lives in contiguous `VirtualAlloc`/`mmap` arenas (`LinearArena`, `FrameStackAllocator`, `PoolAllocator`).
- **Bit-exact determinism:** Compiled with `/fp:precise` (`-fno-fast-math -ffp-contract=off`), fixed 60 Hz timestep, deterministic `PCG32` PRNG, and FNV-1a 64-bit state hashing.
- **Lock-free JobSystem (`geai::jobs`):** Cache-line-aligned (`alignas(64)`) Vyukov MPMC ring queues with cooperative `wait()` and zero heap allocations in `dispatch`/`parallel_for`.

### 2. Multi-Agent Conflict-Free Parallelism (`geai_module`)
- 15–40 sub-agents partition a game into disjoint files (`systems/*.cpp`, `shaders/*.hlsl`, `manifests/*.manifest.json`).
- `geai_agent verify-conflicts <dir> --check-files --repo-root .` statically verifies:
  - Disjoint `owned_files` (with `..` normalization and traversal rejection)
  - Acyclic `after` DAG ordering and no backwards cross-phase edges
  - Zero unordered Write-Write or Read-Write component hazards within any phase
  - Event publisher/subscriber graph (`events_published` / `events_subscribed`)
- `MultiModuleOrchestrator` loads multiple ABI v4 `.dll` modules simultaneously with isolated `LinearArena` persistent slices, atomic shadow-copy hot-reload (rolling back cleanly on compile/load errors), a deterministic per-tick Event Bus (`kMaxEventsPerTick = 1024`), and full `save_all_snapshots`/`restore_all_snapshots` rollback.

### 3. DirectX 11 HDR & 3D Pipeline (`geai_gpu`)
- Zero third-party dependencies (Windows SDK `d3d11`, `d3dcompiler`, `dxgi`, WIC).
- **Render pipeline:**
  1. 2D/2.5D instanced quads (Alpha + Additive blend, texture atlas, 64 dynamic point lights, 32 ray-tested 2D shadow occluders) and/or 3D meshes (`Mat4` transforms, cube/plane/sphere/cylinder + UV `.obj`, 8 dynamic 3D point lights, `Fog3D`) render into an `R16G16B16A16_FLOAT` HDR target.
  2. Half-res bright-pass extraction + 9-tap separable Gaussian blur ping-pong pass.
  3. ACES filmic tonemapping + bloom composite (default or hot-reloadable custom `ps_5_0` HLSL post-process shader).
  4. Crisp post-tonemap screen-space UI rects, 5×9 bitmap HUD text, and optional 2D/3D wireframe debug overlays.
- **Headless Vision-QA:** Hardware D3D11 with automatic WARP software fallback captures lossless PNG frames and N-frame `KeyframeStrip` contact sheets for AI visual inspection and `diff-png` regression checks.

### 4. Spatial Audio & Polyglot C ABI
- 44.1 kHz stereo procedural chiptune mixer (`geai::audio::Mixer`) with constant-power stereo panning, `compute_spatial_2d()` attenuation, soft-clipping limiter, WASAPI live playback, and headless `--export-wav`.
- `geai.dll` (`engine/include/geai/engine_api.h`) exposes both raw `GeaiWorld` and full `GeaiGame` (including `hot_reload`, `load_level`, `set_variable`, `poll_audio_pcm`, `observe_json`, `render`, snapshots, and `playtest`) to C, Python, TypeScript/Node/Bun, and C#/.NET.
