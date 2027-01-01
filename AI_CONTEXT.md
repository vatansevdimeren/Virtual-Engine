# AI_CONTEXT.md — Compact Project Map (Read This First, Do NOT Load Whole Repo)

> **Token Rule for AI Agents:** Read ONLY this file first (~150 lines), then open **only** the 1–2 headers/files relevant to your task from the lookup table below. Do **not** scan or ingest the entire repository into context.

---

## 1. What This Repo Is
**Virtual Engine (`GameEngineForAI` v11.0.0 / ABI v5.6)** — Zero-dependency, bare-metal **C++20** AI-First Deterministic Game Engine (2D / 2.5D / 3D) built for **15–40 parallel AI coding agents** with **zero MCP servers** and **zero extra API keys** required.

- **Build Standard:** C++20 & C11, MSVC `/W4 /WX /permissive- /fp:precise` (**0 warnings**, **0 memory leaks**, **0 third-party deps**).
- **Determinism:** Fixed 60 Hz, `/fp:precise` (`-fno-fast-math -ffp-contract=off`), `PCG32`, FNV-1a 64-bit hashes, `LinearArena` `memcpy` snapshots.
- **Namespace:** `geai::` (C ABIs in `engine_api.h` & `module_api.h` use `extern "C"`).
- **Honest Architecture Boundary:**
  - **Wired Runtime Systems** (`geai_agent` + DX11 + WASAPI + ABI v5.6, **166** nullable `GeaiHostContext` callbacks + `struct_size`/`abi_minor`/`GEAI_HOST_HAS`): Multi-DLL orchestrator, `get_last_error`, structured `anomaly_details` (`tick`/`callback`/`reason`), Chrome Trace export (`trace_export.hpp`, `--trace-out`), full input/window/audio-voice/sandboxed-save callbacks, 1024-slot `pixel_art`-aware texture cache, live hot-reload (DLL/HLSL/`style.json`/`input_map.json`), F2 **Entity Inspector**, OBB-aware 15-axis SAT **3D rigid-body physics** (`physics_3d_add_dynamic_box`/`sphere`/`capsule`/`remove_body`/`step`, `physics_3d_set_terrain` live heightmap collider, `physics_3d_set_body_flags` kinematic/CCD/`gravity_scale`, `get_body_vel`/`set_body_pos`/`add_force`/`add_torque`, `rot`/`ang_vel`, `apply_impulse_at_point`, `sleeping`, `set_body_material`, `set_body_filter`, `add_joint`/`remove_joint`, `add_joint_ex` Fixed/Hinge/Slider, `physics_3d_debug_draw`, `raycast_all`, `sphere_cast`, `poll_contacts`/`GeaiPhysicsContact3D`), **4-wheel raycast vehicle physics** (`vehicle_3d_create`/`step`/`get_state`/`destroy`, native terrain heightmap integration), capsule **character controller** (`character_3d_move_and_slide`), **Verlet cloth/rope/chain 3D** (`verlet_chain_3d_create`/`set_pin`/`step`/`destroy`), persistent **3D particle emitters** (`particle_3d_create_emitter`/`update_emitter`/`burst`/`step`/`destroy_emitter`, billboard & spinning 3D mesh debris), **mesh LOD groups + Gribb-Hartmann frustum culling** (`mesh_lod_group_create`, `emit_mesh_3d_lod`, `mesh_lod_group_destroy`), `set_viewport_3d` (multi-viewport/split-screen), `create_terrain_3d`/`terrain_3d_sample_height` (`GeaiTerrainConfig3D`), `spline_3d_create`/`sample`/`destroy`, `ik_solve_two_bone_3d` (`GeaiTwoBoneIkResult3D`), `ik_solve_fabrik_3d` (FABRIK multi-bone chain IK, up to 32 joints), `camera_screen_to_ray_3d`, `camera_is_aabb_visible_3d`, `camera_spring_arm_3d`, **Cinemachine-style 3D camera rig** (`camera_rig_3d_create`/`update`/`add_trauma`/`destroy`), `world_to_screen_3d`, 3D NavMesh (`nav_3d_*`), **non-blocking UDP + deterministic rollback netcode** (`net_udp_bind`/`send`/`recv`/`close`, `net_rollback_create`/`submit_input`/`step`/`destroy`), **PBR v3 / Toon / Unlit / Foliage / Terrain Splat** (`emit_mesh_3d_pbr_v3`/`GeaiMesh3DMaterialExt`: `GEAI_SHADING_FOLIAGE` (3) wind sway + subsurface translucency, `GEAI_SHADING_TERRAIN_SPLAT` (4) triplanar height/slope splatting), 8 built-in primitives (`CONE`/`CAPSULE`/`TORUS`/`WEDGE`), `update_mesh_3d`, `emit_mesh_3d_instanced` (+ shadow casters), **Skinned PBR v2**, `blend_glb_animations`, **16 GGX spot lights**, `set_directional_light_3d`, **dynamic atmosphere & weather** (`set_time_of_day_3d`, `step_atmosphere_3d` advancing clock/weather/wind/lightning & foliage wind params), `emit_billboard_3d_ex`, `emit_decal_3d_ex`, `emit_trail_3d`, DX11 AAA shaders (**3-cascade CSM `3072×1024` shadow atlas** via `ShadowConfig3D::cascade_count`, **1024×1024 primary spot-light shadow map** with 3×3 PCF, `set_post_process_v3` **AgX/ACES/Neutral** + 8-tap bokeh **DoF** + 12-tap radial **Volumetric Sun Shafts**, `set_post_process_v4` **Screen-Space Reflections (SSR)** + **1024×1024 spot shadow** + customizable **Toon Outline Ink Color**, hemisphere sky/horizon/ground IBL + Fresnel sky reflection, inverted-hull back-face toon outline pass, upgraded Gerstner water with Fresnel/sun glint/backlit crest glow/wave-crest foam, height+exp fog, SSAO, 2-level HDR Bloom, **CAS** via `PostProcessConfig::sharpen_strength` / `set_post_process_sharpen`, mipmaps + 16× aniso + alpha sort + GPU timing), styled HUD/UI (`measure_text`, `emit_text_ex`/`GeaiTextStyle`, `emit_ui_image`, `emit_ui_rounded_rect`, `emit_ui_circle`, `ui_button`/`ui_slider`), `emit_sfx_material_3d` (`GEAI_MAT_SFX_*`), `audio_set_bus_lowpass` (independent per-bus Biquad low-pass filter on SFX (1), Music (2), Ambient (3) before Master (0)), `audio_3d_add_reverb_zone`/`clear_reverb_zones`, `update_wav_voice_3d_ex` (Doppler + occlusion), declarative 3D levels (`level_3d.hpp`), procedural 3D mesh recipes (`procedural_mesh_3d.hpp`), `input_map.json`, `build-game` (auto `vcvars64.bat`), `smoke.scenario.json`, glTF 2.0/GLB, `.gpak` VFS, `--som`, and **1×3 `--multi-cam`**.
  - **Header-Only C++20 Libraries** (`engine/include/geai/*.hpp`, 83 total headers): Embeddable deterministic modules (OBB/CCD, vehicles, terrain, navmesh 3D, GOAP/EQS, behavior trees, IK, motion matching, rollback netcode, reflection, 3D level format, procedural 3D mesh recipes, Visual Labs for VFX/Materials/Post-FX, Chrome Trace export, etc.) tested via CTest and `#include`d directly by gameplay DLLs as needed.

---

## 2. Build, Test & Agent Gate Commands (Windows / VS 2022)

```powershell
# Build & run CTests (presets: debug, debug-asan, release, release-avx2) + optional PATH install (tools/install.ps1)
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake --build --preset release && ctest --preset release --output-on-failure'

# Multi-agent conflict & ownership gate (must exit 0 before merge)
.\build\release\geai_agent.exe verify-conflicts games\neon_crypt\manifests --check-files --repo-root .

# Discover every engine capability, callback, preset & anti-slop gate in one compact JSON
.\build\release\geai_agent.exe capabilities

# Persistent zero-cold-start JSON-RPC daemon (ping / capabilities / exec / session_* / quit)
.\build\release\geai_agent.exe daemon

# Create user-configurable art direction & anti-slop quality contract (presets: tactical_clean, pixel_art, noir, cozy_pastel, retro_crt, cyberpunk, custom)
.\build\release\geai_agent.exe style-init games\my_game\style.json --preset pixel_art

# Generate deterministic 2D textures/sprites, procedural 3D .glb meshes, and procedural .wav SFX
.\build\release\geai_agent.exe asset-gen games\my_game\assets\brick.png --kind brick --size 64 --style games\my_game\style.json
.\build\release\geai_agent.exe asset-gen-3d games\my_game\assets\tree.glb --kind tree
.\build\release\geai_agent.exe asset-gen-3d games\my_game\assets\prop.glb --mesh-json prop.recipe.json --preview-out prop_turntable.png --size 256
.\build\release\geai_agent.exe sfx-gen games\my_game\assets\laser.wav --kind laser --duration 0.2
.\build\release\geai_agent.exe level3d-validate games\my_game\levels\arena.level3d.json
.\build\release\geai_agent.exe level3d-preview games\my_game\levels\arena.level3d.json --out arena_preview.png
.\build\release\geai_agent.exe level3d-patch games\my_game\levels\arena.level3d.json patch.json --out arena_patched.level3d.json

# Visual / Look-Dev Labs (shared lookdev_stage.hpp — verify before integrating into gameplay DLLs)
.\build\release\geai_agent.exe vfx-init fx.vfx.json --preset explosion --overwrite
.\build\release\geai_agent.exe vfx-validate fx.vfx.json
.\build\release\geai_agent.exe vfx-preview fx.vfx.json --out vfx_strip.png --frames 6 --audit-visual
.\build\release\geai_agent.exe mat-init steel.mat.json --preset brushed_steel --overwrite
.\build\release\geai_agent.exe mat-validate steel.mat.json
.\build\release\geai_agent.exe mat-preview steel.mat.json --out mat_strip.png --audit-visual
.\build\release\geai_agent.exe fx-init look.fx.json --preset cyberpunk_bloom --overwrite
.\build\release\geai_agent.exe fx-validate look.fx.json
.\build\release\geai_agent.exe fx-preview look.fx.json --out fx_strip.png --audit-visual

# Scaffold a complete non-slop multi-agent starter game (templates: topdown, platformer, fps3d, racing3d)
.\build\release\geai_agent.exe new-game games\my_game --name my_game --template topdown --style pixel_art

# Cook an external PNG sprite (auto background removal, tight alpha crop, resize) or 3D .glb asset (PBR/skin/anim)
.\build\release\geai_agent.exe asset-cook raw_sprite.png cooked_sprite.png --width 128 --height 128
.\build\release\geai_agent.exe asset-cook-3d model.glb --out dist\cooked_model

# Autonomous persona-driven QA bot (explorer | combat | speedrunner) + visual audit + coverage heatmap
.\build\release\geai_agent.exe playtest-bot build\release\apex_horizon.dll --persona explorer --ticks 300 --visual-audit --out heatmap.json

# One-command build wrapper for scaffolded game modules
.\build\release\geai_agent.exe build-game games\my_game

# All-in-one Master QA Gate (conflicts + determinism + scenario assertions + anti-slop visual audit)
.\build\release\geai_agent.exe qa-gate build\release\apex_horizon.dll --manifests games\apex_horizon\manifests --scenario games\apex_horizon\smoke.scenario.json --repo-root . --style tactical_clean --out qa_strip.png

# Package a gameplay DLL + assets (.gpak) + runner into a standalone playable folder
.\build\release\geai_agent.exe package build\release\apex_horizon.dll --out dist\apex_horizon --assets games\apex_horizon\manifests --name apex_horizon

# Headless DLL run (+ --pak VFS, --som Vision-AI overlay, --multi-cam 1x3 sheet) + determinism + snapshot + anti-slop audit
.\build\release\geai_agent.exe module-run build\release\neon_crypt.dll --ticks 180 --frames 4 --style noir --pak dist\assets.gpak --debug --verify-determinism --verify-snapshot --out strip.png
.\build\release\geai_agent.exe module-run build\release\apex_horizon.dll --ticks 60 --frames 1 --som --som-json som.json --out som.png
.\build\release\geai_agent.exe module-run build\release\apex_horizon.dll --ticks 60 --multi-cam --out multicam.png
.\build\release\geai_agent.exe audit-visual strip.png --frames 4 --style noir

# Scaffold a new conflict-free agent system + manifest
.\build\release\geai_agent.exe scaffold games\my_game my_sys --phase simulation --owner agent-my-sys [--3d] [--with-shader]

# Inspect live context (low-token JSON), DLL, benchmark, diff PNGs, or check HLSL shader
.\build\release\geai_agent.exe context-dump build\release\neon_crypt.dll --ticks 60
.\build\release\geai_agent.exe inspect-dll build\release\neon_crypt.dll
.\build\release\geai_agent.exe benchmark build\release\neon_crypt.dll --ticks 3600 --trace-out trace.json
.\build\release\geai_agent.exe diff-png a.png b.png --out diff.png --threshold 0.0
.\build\release\geai_agent.exe check-shader games\neon_crypt\shaders\neon_crypt.hlsl
```

---

## 3. Lazy-Load Header & Module Lookup Table

Open **only** the row matching your task:

| Domain | Header (`engine/include/geai/`) | Implementation (`engine/src/`) | Test (`tests/`) |
| :--- | :--- | :--- | :--- |
| **Core Types & RNG** | `types.hpp` | header-only | — |
| **Arenas & Tracker** | `memory.hpp` | `memory/platform_memory.cpp`, `allocators.cpp` | `test_memory.cpp` |
| **Lock-Free Jobs** | `jobs.hpp` | `jobs/job_system.cpp` | `test_jobs.cpp` |
| **SoA ECS & Snapshots** | `ecs.hpp` | `ecs/world.cpp` | `test_ecs.cpp` |
| **2D SIMD Physics** | `physics.hpp` | `physics/physics_2d.cpp` | `test_physics.cpp` |
| **3D Physics (FPS/3D)** | `physics3d.hpp` | header-only | `test_physics3d_particles.cpp` |
| **SoA Particles** | `particles.hpp` | header-only | `test_physics3d_particles.cpp` |
| **A\* & Flow-Field Nav** | `nav.hpp` | header-only | `test_nav_procgen.cpp` |
| **Noise/BSP/Tilemap** | `procgen.hpp` | header-only | `test_nav_procgen.cpp` |
| **Easing/Tween/FSM** | `anim.hpp` | header-only | `test_anim_ui.cpp` |
| **GPU UI Widgets** | `ui.hpp` | header-only | `test_anim_ui.cpp` |
| **Binary Save/Load** | `save.hpp` | header-only | `test_save_net.cpp` |
| **Rollback Netcode** | `net.hpp` | header-only | `test_save_net.cpp` |
| **Spatial Audio & WAV** | `audio.hpp`, `audio_output.hpp` | `audio/*.cpp`, `platform/audio_output.cpp` | `test_audio.cpp` |
| **DX11 2D/3D GPU** | `gpu_renderer.hpp`, `sprite_atlas.hpp` | `render/dx11_renderer.cpp` | `test_gpu_renderer.cpp` |
| **ABI v5.6 Hot-Reload** | `module_api.h`, `module_host.hpp` | `module/module_host.cpp`, `agent/host_bridge.cpp`, `agent/context_window.cpp` | `test_module_v2.cpp`, `test_v62_glb_vfs.cpp`, `test_v70_runtime_abi.cpp`, `test_v81_runtime.cpp`, `test_abi_v55.cpp`, `test_abi_v56.cpp` |
| **Trace, Level3D & ProcMesh** | `trace_export.hpp`, `level_3d.hpp`, `procedural_mesh_3d.hpp` | header-only / `agent/` | `test_agent_suite.cpp` |
| **Style & Anti-Slop QA** | `style.hpp`, `anti_slop.hpp`, `vector_art.hpp` | header-only | `test_style_audit.cpp` |
| **Scene/Assets/Input/Level/QA** | `scene.hpp`, `materials_assets.hpp`, `input_map.hpp`, `level_kit.hpp`, `sequencer_qa.hpp` | header-only | `test_agent_suite.cpp` |
| **glTF 2.0 / GLB 3D Loader** | `gltf.hpp` | header-only | `test_gltf.cpp` |
| **Behavior Tree / Utility / Boids** | `behavior_ai.hpp` | header-only | `test_behavior_ai.cpp` |
| **Skeletal Anim & LBS Skinning** | `skeleton.hpp` | header-only | `test_skeleton.cpp` |
| **RPG Dialogue / Quest / Loot** | `rpg_systems.hpp` | header-only | `test_rpg_systems.cpp` |
| **Audio DSP (Reverb/Delay/FM)** | `audio_dsp.hpp` | header-only | `test_audio_dsp.cpp` |
| **Camera Rig / i18n / Profiler** | `camera_i18n.hpp` | header-only | `test_camera_i18n.cpp` |
| **3D Terrain & Biome Scatter** | `terrain.hpp` | header-only | `test_terrain.cpp` |
| **3D Splines & Trigger Volumes** | `splines_triggers.hpp` | header-only | `test_splines_triggers.cpp` |
| **2D Quadtree & 3D BVH Spatial** | `spatial.hpp` | header-only | `test_spatial.cpp` |
| **3D Char Controller & Verlet Joints** | `character_joints.hpp` | header-only | `test_character_joints.cpp` |
| **4-Wheel Vehicle Physics** | `vehicle.hpp` | header-only | `test_vehicle.cpp` |
| **Time-of-Day & Weather Atmosphere** | `atmosphere.hpp` | header-only | `test_atmosphere.cpp` |
| **Inventory, Crafting & SkillTree** | `crafting_economy.hpp` | header-only | `test_crafting_economy.cpp` |
| **Combat Frame-Data & InputBuffer** | `combat_frames.hpp` | header-only | `test_combat_frames.cpp` |
| **Playtest Telemetry & Heatmaps** | `analytics.hpp` | header-only | `test_analytics.cpp` |
| **External WAV Loader & Mixer** | `wav_loader.hpp` | header-only | `test_wav_loader.cpp` |
| **Asset-Cook (BG Remove/Crop/Resize)** | `asset_cook.hpp` | header-only | `test_asset_cook.cpp` |
| **3D Inverse Kinematics (2-Bone/FABRIK)** | `ik_solver.hpp` | header-only | `test_ik_solver.cpp` |
| **WinSock2 Non-Blocking UDP + CRC32** | `udp_transport.hpp` | header-only | `test_udp_transport.cpp` |
| **Zero-Slop Genre Game Templates** | `game_templates.hpp` | header-only | `test_game_templates.cpp` |
| **Advanced 3D Physics (OBB/CCD/Heightmap)** | `physics_advanced.hpp` | header-only | `test_physics_advanced.cpp` |
| **HD Flex/Grid UI Layout Widgets** | `ui_layout.hpp` | header-only | `test_ui_layout.cpp` |
| **Rollback & State-Sync Netcode** | `netcode.hpp` | header-only | `test_netcode.cpp` |
| **`.gpak` Binary Asset Archive** | `pak_archive.hpp` | header-only | `test_pak_archive.cpp` |
| **Cross-Platform HAL** | `platform_hal.hpp` | header-only | `test_platform_hal.cpp` |
| **LRU Generational Resource Cache** | `resource_cache.hpp` | header-only | `test_resource_cache.cpp` |
| **Declarative JSON Prefab Registry** | `prefab.hpp` | header-only | `test_prefab.cpp` |
| **3D Spatial Audio & Doppler Solver** | `audio_3d.hpp` | header-only | `test_audio_3d.cpp` |
| **3D NavMesh, Funnel & RVO Crowd** | `navmesh_3d.hpp` | header-only | `test_navmesh_3d.cpp` |
| **GOAP, EQS & AI Perception** | `ai_tactical.hpp` | header-only | `test_ai_tactical.cpp` |
| **Frustum Culling, LOD & World Streaming** | `world_streaming.hpp` | header-only | `test_world_streaming.cpp` |
| **Declarative Frame/Render Graph** | `render_graph.hpp` | header-only | `test_render_graph.cpp` |
| **Zero-UB Runtime Type Reflection** | `reflection.hpp` | header-only | `test_reflection.cpp` |
| **Voronoi Fracture & Acoustic Zones** | `destruction_acoustics.hpp` | header-only | `test_destruction_acoustics.cpp` |
| **Motion Matching, BlendSpaces & Ragdoll** | `motion_matching.hpp` | header-only | `test_motion_matching.cpp` |
| **Conflict Checker** | `conflict_checker.hpp` | `module/conflict_checker.cpp` | `test_module_v2.cpp` |
| **Agent CLI (`geai_agent`)** | — | `main_agent.cpp` | `agent_*` CTests |
| **Observer & PNG** | `observer.hpp`, `image.hpp` | `observer/*.cpp` | `test_observer.cpp` |
| **Pure C11 ABI (`geai.dll`)** | `engine_api.h` | `ipc/c_api.cpp`, `ipc/c_api_game.cpp` | `test_c_api.c` |
| **Blueprint Studio** | `blueprint.hpp`, `game.hpp`, `playtest.hpp`, `studio.hpp` | `game/*.cpp`, `studio/*.cpp`, `ai/*.cpp` | `test_game.cpp`, `test_studio.cpp` |
| **Visual / Look-Dev Labs** | `vfx_lab.hpp`, `material_lab.hpp`, `postfx_lab.hpp` | `agent/lookdev_stage.hpp`, `agent/cmd_vfx.cpp`, `agent/cmd_material.cpp`, `agent/cmd_postfx.cpp` | `test_vfx_lab.cpp`, `test_visual_labs.cpp`, `agent_{vfx,mat,fx}_*` |

---

## 4. Showcase Games & Polyglot Examples
- **2.5D Action-Roguelike DLL:** `games/neon_crypt/` (7 modular `systems/*.cpp` + `shaders/neon_crypt.hlsl` + `manifests/*.manifest.json`).
- **3D Action Arena DLL:** `games/cyber_arena/` (articulated 6-bone GPU-skinned cyber-mech hero via `emit_mesh_3d_skinned_pbr_v2`, capsule character controller, dynamic arena spotlights, 3 modular `systems/*.cpp` + `manifests/*.manifest.json`).
- **3D Open-Canyon Rover DLL:** `games/apex_horizon/` (procedural terrain + directional shadows + skybox + PBR + GPU instancing + water + decals + `manifests/*.manifest.json`).
- **PyroForge VFX Showcase DLL:** `games/vfx_showcase/` (live `BEFORE / AFTER` Particle Lab showcase with 4 elemental stations + multi-layer explosions + `[V]` toggle).
- **7 Declarative JSON Games:** `games/*.json` (playable via `geai_studio.exe play <file.json>`).
- **Polyglot Wrappers (full CLI/daemon parity):** `examples/python/` (`geai.py`, `geai_gym.py`, `benchmark_rl.py`), `examples/typescript/` (`geai.ts`), `examples/csharp/` (`GeaiNative.cs`, `GeaiAgentClient.cs`).

---

## 5. Multi-Agent Rules (Zero-Conflict Protocol)
1. Never edit files outside your assigned `owned_files` list.
2. Never edit `CMakeLists.txt` or core headers unless explicitly assigned.
3. For gameplay DLLs: store **all** state in `ctx->persistent_state` (trivially copyable POD, zero globals, zero heap in `on_tick`), null-check every `GeaiHostContext` callback, and declare `reads`/`writes`/`after`/`events_*`/`owned_files` in `manifests/<name>.manifest.json`.
4. Full multi-agent protocol: see `AGENTS.md`. Skill workflow: see `.agents/skills/virtual-engine/SKILL.md`. Architecture diagrams: see `docs/ARCHITECTURE.md`.
