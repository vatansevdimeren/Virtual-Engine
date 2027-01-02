# GameEngineForAI — Technical Architecture (v11.0.0 / ABI v5.6)

## High-Level System Overview

```mermaid
flowchart TD
    subgraph Agents["AI Coding Agents (Zero MCP, Zero Extra API Keys)"]
        CLI_Agents["Claude Code / Gemini CLI / Antigravity / Cursor / Codex"]
        Studio_AI["Built-in WinHTTP AI Director (Optional: geai_studio)"]
    end

    subgraph Gate["Agent Command Processor & Swarm Gatekeeper"]
        AgentCLI["geai_agent.exe (41 commands + persistent JSON-RPC daemon)"]
        Conflict["Conflict Checker (Write-Write, Read-Write, DAG Cycles, File Ownership)"]
        Orchestrator["MultiModuleOrchestrator (ABI v5.6, Atomic Hot-Reload, Event Bus, Snapshots)"]
    end

    subgraph Games["Hot-Reloadable Gameplay DLLs & Blueprints"]
        DLL1["neon_crypt.dll (7 Modular Systems + HLSL)"]
        DLL2["cyber_arena.dll (3 Modular Skinned 3D Systems)"]
        DLL3["apex_horizon.dll (Open-Canyon 3D PBR v2 Showcase)"]
        DLL4["bastion_cove / solaris_citadel / aegis_bastion / vfx_showcase"]
        BP["geai.blueprint/1 JSON Games (7 Built-in)"]
    end

    subgraph Engine["Bare-Metal C++20 Engine Layers (83 Headers)"]
        Core["geai_core (VirtualAlloc Arenas, SoA ECS, Lock-Free JobSystem, SIMD 2D Physics, Spatial Audio)"]
        GPU["geai_gpu (DirectX 11: PBR v2/v3, 3-Cascade CSM, SSR, AgX/DoF/God-Rays, CAS, Bloom, Headless PNG)"]
        Platform["geai_platform (Win32 Window, XInput Gamepad, WASAPI Audio, WIC Picture)"]
        CABI["geai.dll Pure C11 ABI (Python / TypeScript / C#)"]
    end

    CLI_Agents --> AgentCLI
    Studio_AI --> BP
    AgentCLI --> Conflict
    AgentCLI --> Orchestrator
    Orchestrator --> DLL1
    Orchestrator --> DLL2
    Orchestrator --> DLL3
    DLL1 --> GPU
    DLL2 --> GPU
    DLL3 --> GPU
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
- `MultiModuleOrchestrator` loads multiple ABI v5.6 `.dll` modules simultaneously (`GEAI_MODULE_API_VERSION == 5`, `GEAI_MODULE_ABI_MINOR == 6`, `struct_size` + `abi_minor` + `GEAI_HOST_HAS` guards, 166 nullable `GeaiHostContext` callbacks) with isolated `LinearArena` persistent slices, atomic shadow-copy hot-reload (rolling back cleanly on compile/load errors), a deterministic per-tick Event Bus (`kMaxEventsPerTick = 1024`), and full `save_all_snapshots`/`restore_all_snapshots` rollback.

### 3. DirectX 11 HDR & 3D Pipeline (`geai_gpu`)
- Zero third-party dependencies (Windows SDK `d3d11`, `d3dcompiler`, `dxgi`, `ole32`, `windowscodecs`).
- **Render pipeline:**
  1. 2D/2.5D instanced quads (Alpha + Additive blend, 1024-slot `pixel_art`-aware texture cache, 64 dynamic point lights, 32 ray-tested 2D shadow occluders) and/or 3D meshes (`Mat4` transforms, built-in primitives, UV `.obj`, glTF 2.0/GLB multi-mesh & GPU-skinned PBR v2/v3, **mesh LOD groups + frustum culling**, **foliage wind sway**, **triplanar terrain splatting**, **3-cascade `3072×1024` CSM directional shadows** + **1024×1024 spot shadow map**, 64 camera-prioritized 3D point lights + 16 GGX spot lights, 3-wave Gerstner water, decals, trails, height+exponential `Fog3D`, dynamic atmosphere) render into an `R16G16B16A16_FLOAT` HDR target.
  2. Half-res + quarter-res 2-level multi-mip HDR Bloom pyramid with ping-pong Gaussian/Kawase blur + `ddx`/`ddy` depth SSAO + **Screen-Space Reflections (SSR)**.
  3. **AgX / ACES / Neutral** tonemapping, DoF, volumetric sun shafts, color grading, **Contrast Adaptive Sharpening (CAS)**, and bloom composite (default or hot-reloadable custom `ps_5_0` HLSL post-process shader).
  4. Crisp post-tonemap screen-space UI rects, TrueType/bitmap HUD text, optional 2D/3D wireframe debug overlays, and F2 live Entity Inspector.
- **Headless Vision-QA:** Hardware D3D11 with automatic WARP software fallback captures lossless PNG frames, N-frame `KeyframeStrip` contact sheets, Set-of-Mark (`--som`), and 1×3 `--multi-cam` strips (main, overhead, isometric) for AI visual inspection and `diff-png` regression checks.

### 4. Spatial Audio & Polyglot C ABI
- 44.1 kHz stereo procedural chiptune mixer (`geai::audio::Mixer`) with constant-power stereo panning, `compute_spatial_2d()` attenuation, soft-clipping limiter, WASAPI live playback, and headless `--export-wav`.
- `geai.dll` (`engine/include/geai/engine_api.h`) exposes both raw `GeaiWorld` and full `GeaiGame` (including `hot_reload`, `load_level`, `set_variable`, `poll_audio_pcm`, `observe_json`, `render`, snapshots, and `playtest`) to C, Python, TypeScript/Node/Bun, and C#/.NET.
