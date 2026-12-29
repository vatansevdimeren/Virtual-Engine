# Virtual Engine (GameEngineForAI) — Master Engine Architecture Blueprint (v2.3 Baseline, Updated for v10.0.1 / ABI v5.0)

> **Status Note:** The 28-row matrix below captures the v2.3 architecture baseline. As of **v10.0.1 / ABI v5.0** (`77` headers, `83` nullable `GeaiHostContext` callbacks, `29` `geai_agent` commands), the engine also ships `.gpak` VFS, full glTF 2.0 PBR v2/skinning/animation crossfade, 3D capsule character controller, live 3D NavMesh & screen-to-ray picking, 2-level HDR Bloom, 16 GGX spot lights, 3-wave Gerstner water, SSAO, Set-of-Mark (`--som`), `1×3` `--multi-cam`, `playtest-bot`, `build-game`, stateful `session_*` JSON-RPC daemon, and `tools/package_release.ps1`. See [CHANGELOG.md](../CHANGELOG.md) and [AI_CONTEXT.md](../AI_CONTEXT.md) for current details.

> **Mission:** Deliver every core subsystem of a modern AAA/indie game engine (Unreal / Unity / Godot / Bevy) re-engineered from first principles for **bare-metal C++20 performance, bit-exact determinism, zero third-party dependencies, and 15–40 parallel AI coding agents**.

---

## 1. Complete 22-Subsystem Engine Matrix

| # | Subsystem | Industry Equivalent | Virtual Engine Module | Status |
|---|---|---|---|---|
| 1 | **Memory & Allocators** | Custom Frame/Pool/Linear Arenas | `geai/memory.hpp` (`LinearArena`, `PoolAllocator`, `MemoryTracker`) | Production |
| 2 | **Lock-Free Job System** | Unreal TaskGraph / Unity JobSystem | `geai/jobs.hpp` (Vyukov MPMC ring-queue work-stealing) | Production |
| 3 | **SoA ECS & Snapshots** | Unity DOTS / EnTT / Flecs | `geai/ecs.hpp` (SoA storage, `memcpy` snapshot/restore, FNV-1a hash) | Production |
| 4 | **2D & 3D Physics** | Box2D / PhysX / Jolt | `geai/physics.hpp`, `geai/physics3d.hpp` (AABB, Sphere, Capsule, Raycast, SAT) | Production |
| 5 | **DirectX 11 2D/3D GPU Renderer** | Unity URP / Godot Forward+ | `geai/gpu_renderer.hpp`, `dx11_renderer.cpp` (FXAA, HDR Bloom, 2D Shadows, Blinn-Phong + Fresnel, Fog3D, Custom HLSL) | Production |
| 6 | **HD TrueType Typography** | TextMeshPro / Unreal Slate Font | `dx11_renderer.cpp` (384×240 GDI TrueType anti-aliased atlas, bilinear filtered) | Production |
| 7 | **4× SSAA HD Vector/SDF Art** | SVG/Vector Sprite Pipeline | `geai/vector_art.hpp` (`VectorCanvas`, `--vector-json`, `hd_*` presets) | Production |
| 8 | **3D Model Pipelines (OBJ & glTF 2.0/GLB)** | Blender / Tripo / Meshy Import | `gpu_renderer.hpp` (`.obj`) + `geai/gltf.hpp` (`.glb` binary glTF 2.0) | **v2.0** |
| 9 | **Skeletal Animation & Skinning** | Unreal Persona / Godot Skeleton3D | `geai/skeleton.hpp` (`Quat` SLERP, bone hierarchy, clips, crossfade, LBS skinning) | **v2.0** |
| 10 | **Tween, Easing & FSM** | DOTween / Animator | `geai/anim.hpp` (14 easing curves, tweens, state machine) | Production |
| 11 | **Particles (SoA)** | Niagara / Unity VFX | `geai/particles.hpp` (deterministic SoA emitters, burst/stream, color/size curves) | Production |
| 12 | **Navigation & Pathfinding** | Recast / Godot NavMesh | `geai/nav.hpp` (Grid A\*, Flow-Fields, Raycast LOS) | Production |
| 13 | **Game AI (BT + Utility + Steering)** | Unreal Behavior Trees + Blackboard | `geai/behavior_ai.hpp` (Blackboard, BehaviorTree, UtilityAI, Boids/Steering) | **v2.0** |
| 14 | **Procedural Generation** | Houdini / Noise / BSP | `geai/procgen.hpp` (Perlin/Simplex/fBm, BSP dungeons, cellular automata) | Production |
| 15 | **Audio Synthesis & DSP FX** | FMOD / Wwise / MetaSounds | `geai/audio.hpp`, `geai/audio_dsp.hpp` (Biquad LP/HP/BP, Schroeder Reverb, Ping-Pong Delay, ADSR/FM Synth, WASAPI) | **v2.0** |
| 16 | **RPG, Dialogue, Quest & Economy** | YarnSpinner / Quest Machine | `geai/rpg_systems.hpp` (Branching Dialogue, QuestLog, Weighted LootTable, StatSheet + Buffs) | **v2.0** |
| 17 | **Cinemachine Camera Rig & i18n** | Unity Cinemachine + Localization | `geai/camera_i18n.hpp` (Spring follow, deadzone, trauma shake, target-group framing, `LocaleTable`, Chrome-trace profiler) | **v2.0** |
| 18 | **Immediate-Mode GPU UI** | Dear ImGui / Slate | `geai/ui.hpp` (zero-heap `UiContext`, live `F2` Context Window) | Production |
| 19 | **Scene Graph, Prefabs & Patching** | Unity Hierarchy / Godot Scene Tree | `geai/scene.hpp` (UUID DAG, atomic RFC 6902 patch, cycle gate, rollback) | Production |
| 20 | **Materials, Assets, Input & Levels** | Addressables / Enhanced Input / TileMap | `geai/materials_assets.hpp`, `geai/input_map.hpp`, `geai/level_kit.hpp` | Production |
| 21 | **Save/Load & Rollback Netcode** | GGPO / Binary Serialization | `geai/save.hpp`, `geai/net.hpp` (CRC32, versioned snapshots, rollback frames) | Production |
| 22 | **Multi-Agent Swarm & Anti-Slop QA** | CI/CD + Vision QA + DAG Gate | `geai/module_api.h`, `geai/conflict_checker.hpp`, `geai/style.hpp`, `geai/anti_slop.hpp`, `geai/sequencer_qa.hpp`, `geai_agent qa-gate` | Production |
| 23 | **3D Terrain, Splines & Spatial BVH** | Unreal Landscape / Splines / Broadphase | `geai/terrain.hpp`, `geai/splines_triggers.hpp`, `geai/spatial.hpp` (Quadtree2D + Bvh3D) | **v2.1** |
| 24 | **3D Character Ctrl & Verlet Joints** | CharacterMovement / Cloth / Ropes | `geai/character_joints.hpp` (coyote-time, step-up, wall-slide, Distance/Spring/Verlet) | **v2.2** |
| 25 | **4-Wheel Vehicle Physics** | Chaos Vehicles / WheelCollider | `geai/vehicle.hpp` (suspension, Ackermann steer, drift, 6-speed gearbox, nitro) | **v2.2** |
| 26 | **Time-of-Day & Weather Atmosphere** | Ultra Dynamic Sky / Weather | `geai/atmosphere.hpp` (24h solar arc, sky palette, 7 weather types, wind, lightning) | **v2.2** |
| 27 | **Inventory, Crafting, Combat & Analytics** | Survival / Fighting / Telemetry | `geai/crafting_economy.hpp`, `geai/combat_frames.hpp`, `geai/analytics.hpp` (Heatmap2D PNG) | **v2.2** |
| 28 | **External WAV, Asset-Cook, 3D IK, UDP & Templates** | Audio/Import/IK/Sockets/Starter Kits | `geai/wav_loader.hpp`, `geai/asset_cook.hpp`, `geai/ik_solver.hpp`, `geai/udp_transport.hpp`, `geai/game_templates.hpp` | **v2.3** |

---

## 2. Core Architectural Invariants

1. **Zero Third-Party Dependencies:** Only C++20/C11 standard library + Windows system SDK (`d3d11`, `dxgi`, `d3dcompiler`, `gdi32`, `wincodec`, `wasapi`, `xinput`, `winhttp`).
2. **Bit-Exact Determinism:** Fixed 60 Hz timestep, MSVC `/fp:precise`, `PCG32` PRNG, FNV-1a 64-bit state hashing, `LinearArena` `memcpy` snapshots.
3. **Zero Memory Leaks & Zero Warnings:** Compiled with `/W4 /WX /permissive- /fp:precise` and validated under MSVC CRT debug heap (`_CrtSetDbgFlag`) + `MemoryTracker`.
4. **AI-Agent-First Ergonomics:**
   - Every authoring tool has a **CLI-first JSON contract** (`geai_agent <cmd>`).
   - Every destructive mutation is **schema-validated & atomic** (RFC 6902 patches, static conflict DAG, level reachability gate).
   - Every visual output is **user-directed (`style.json`) and anti-slop audited (`audit-visual`, `test-scenario`)**.

---

## 3. Parallel Multi-Agent Development Workflow

1. **Discover Capabilities:** `geai_agent capabilities`
2. **Lock User Art Direction:** `geai_agent style-init games/<g>/style.json --preset <preset>`
3. **Scaffold & Partition:** `geai_agent new-game` / `geai_agent scaffold` with disjoint `owned_files`
4. **Author Assets (HD Vector / glTF / OBJ / Procedural):** `geai_agent asset-gen` + `geai_agent asset-verify`
5. **Validate Levels, Scenes & Inputs:** `level-validate`, `scene-validate`, `input-validate`, `verify-conflicts`
6. **Build & Gate:** `cmake --build --preset release` -> `ctest` -> `module-run --verify-determinism --verify-snapshot` -> `audit-visual` -> `test-scenario`
