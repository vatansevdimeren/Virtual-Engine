# Virtual Engine v5.0 — AAA Gap Analysis & Architecture Brainstorm Log (Historical)

> **Historical Log (v5.0.0):** Captures the v4.0 → v5.0 transition. For current **v10.0.1 / ABI v5.0** capabilities (77 headers, 83 callbacks, 29 CLI commands), see [CHANGELOG.md](../CHANGELOG.md) and [AI_CONTEXT.md](../AI_CONTEXT.md).

> Research-backed comparison against modern AAA engines (Unreal Engine 5, Frostbite, id Tech, Decima, Godot 4) + concrete implementation log.

## 1. AAA Gap Matrix (v4.0 → v5.0)

| Domain | What AAA Engines Have | v4.0 Status | v5.0 AAA Solution (Implemented) |
|---|---|---|---|
| **GPU Ambient Occlusion** | Real depth-buffer **SSAO** darkening creases & contact corners | Height-only contact AO | **`R24G8_TYPELESS` Depth SRV + 12-tap Screen-Space SSAO** in `dx11_renderer.cpp` |
| **Cinematic Post-FX** | Color grading (temperature, tint, saturation, contrast, grain, CA) | ACES + Bloom + Vignette only | **Full Cinematic Color Grading Stack** in `PostProcessConfig` & `kPostCompositePS` |
| **Skeletal Performance** | **GPU Hardware Skinning** (bone matrix palette in VS) for 100+ NPCs | CPU LBS skinning only | **`draw_3d_mesh_skinned` + `kMesh3DSkinnedVS` + 64-bone `BonePaletteCB`** |
| **3D Navigation & Crowds** | **NavMesh + Funnel String-Pulling + RVO2 Crowd Avoidance** | 2D Grid A* & Flow-Field only | **`geai/navmesh_3d.hpp`** (Convex polygon NavMesh, portal A*, Funnel, RVO) |
| **Tactical Game AI** | **GOAP** (F.E.A.R.) + **EQS** (Unreal) + **Sight/Hearing Perception** | BehaviorTree + UtilityAI only | **`geai/ai_tactical.hpp`** (Bitmask A* GOAP, EQS spatial scorer, Perception) |
| **Open-World Streaming** | **World Partitioning** + **6-Plane Frustum Culling** + **Mesh LODs** | Single-zone scenes | **`geai/world_streaming.hpp`** (Cell streaming, `Frustum3D`, LOD hysteresis) |
| **Frame Architecture** | **Declarative Render Graph (Frame Graph)** with dead-pass culling | Fixed hardcoded pass order | **`geai/render_graph.hpp`** (DAG compiler, dead-pass culling, aliasing, Mermaid) |
| **Reflection & Tooling** | **Runtime Type Reflection** + Auto-JSON/Binary Serialization | Manual JSON code per struct | **`geai/reflection.hpp`** (`TypeRegistry`, field metadata, auto-serialize) |
| **Destruction & Acoustics** | **Voronoi Fracture / Debris** + **Surface Material Acoustic Routing** | Static rigid bodies | **`geai/destruction_acoustics.hpp`** (Voronoi shards + surface footstep/reverb) |

## 2. Iterative Brainstorm Ideas Log (Next-Horizon Enhancements)

- **Idea 1 — GPU Depth-Reconstructed SSAO without a G-Buffer:** By switching the main DX11 depth buffer from `D24_UNORM_S8_UINT` to `R24G8_TYPELESS` (binding `D24_UNORM_S8_UINT` for DSV and `R24_UNORM_X8_TYPELESS` for SRV), we get real Screen-Space Ambient Occlusion in `kPostCompositePS` with **zero extra geometry passes**!
- **Idea 2 — GPU Skinning Sharing the Exact PBR + Shadow Pixel Shader:** If `kMesh3DSkinnedVS` outputs the exact same `PSIn` struct as `kMesh3DVS`, skinned characters automatically inherit **GGX PBR, Normal/ORM maps, 3×3 PCF Soft Shadows, Fog3D, and 8 Point Lights** for free!
- **Idea 3 — AI-Agent-Friendly Reflection + EQS + GOAP:** Human devs love EQS/GOAP, and AI coding agents love them *even more* because they are 100% declarative data (goals, preconditions, spatial scorers) instead of brittle 500-line `if/else` spaghetti!
- **Idea 4 — Render Graph Mermaid Export:** Adding `export_mermaid()` to `RenderGraph` lets AI agents visually inspect GPU pass dependencies and dead-pass culling just like `verify-conflicts --mermaid` does for gameplay systems!
- **Idea 5 — Future v6.0 Ideas (Next Horizon):**
  - DirectX 12 / Vulkan Compute Clustered Deferred Lighting (1,024+ dynamic lights)
  - Temporal Anti-Aliasing (TAA) + FSR-style Spatial/Temporal Upscaler
  - 3-Cascade Shadow Maps (CSM) for 10 km+ open worlds
  - Cloth & Soft-Body Position-Based Dynamics (XPBD) on GPU Compute Shaders
  - Procedural Dialogue / Lip-Sync Viseme Timeline synchronized with `wav_loader.hpp`
