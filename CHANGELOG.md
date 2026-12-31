# Changelog

All notable changes to **GameEngineForAI** are documented in this file.

## [11.0.0] - 2027-01-01

### Added — ABI v5.6 (166 Host Callbacks, 16 New), Mesh LOD + Frustum Culling, Verlet 3D, Dynamic Atmosphere Stepping, UDP/Rollback Netcode, Foliage & Terrain Splat Shaders & 240 CTests
- **Mesh LOD Groups + Automatic Frustum Culling (ABI v5.6)**:
  - Added `mesh_lod_group_create`, `emit_mesh_3d_lod` (Gribb-Hartmann frustum sphere cull + distance-hysteresis LOD selection), and `mesh_lod_group_destroy`.
- **Verlet Cloth / Rope / Chain 3D (ABI v5.6)**:
  - Added `verlet_chain_3d_create`, `verlet_chain_3d_set_pin`, `verlet_chain_3d_step`, and `verlet_chain_3d_destroy`.
- **Dynamic Atmosphere Stepping (ABI v5.6)**:
  - Added `step_atmosphere_3d` (advances 24h day/night clock, weather crossfades, wind gusts, lightning, and feeds wind parameters to foliage shaders).
- **Non-Blocking UDP Peer + Deterministic Rollback Netcode (ABI v5.6)**:
  - Added `net_udp_bind`, `net_udp_send`, `net_udp_recv`, `net_udp_close`, `net_rollback_create`, `net_rollback_submit_input`, `net_rollback_step`, and `net_rollback_destroy`.
- **DX11 Shading Modes v11.0.0**:
  - `GEAI_SHADING_FOLIAGE` (3): GPU vertex wind sway driven by world time/wind vector + sun-backlit subsurface translucency.
  - `GEAI_SHADING_TERRAIN_SPLAT` (4): height/slope-based procedural triplanar rock, grass/soil, and high-altitude snow splatting in a single pass.

### Fixed — DSP Isolation, Capabilities & Docs Parity
- **Per-Bus Low-Pass DSP**: `audio_set_bus_lowpass` now filters SFX (1), Music (2), and Ambient (3) buses independently before summing into Master (0).
- **`geai_agent capabilities`**: Now reports `11.0.0` / `5.6` with all 32 CLI commands and all 166 ABI v5.6 callbacks.
- **SDK & Showcase Sync**: Synced `examples/{python,typescript,csharp}/README.md` and `games/{apex_horizon,cyber_arena,neon_crypt}` to `v11.0.0 / ABI v5.6`.
- **Tests**: **120 Debug + 120 Release = 240 CTests** (including `test_abi_v56`), zero warnings, zero CRT memory leaks, zero third-party dependencies.

## [10.5.0] - 2026-12-31

### Added — ABI v5.5 (150 Host Callbacks, 12 New), SSR, Spot-Light Shadows, Vehicle Physics, Camera Rig, FABRIK IK, Dynamic Atmosphere, Bus Low-Pass DSP & 238 CTests
- **Post-Process v4, Screen-Space Reflections, Spot-Light Shadows & Toon Ink (`set_post_process_v4`, `GeaiPostProcessV4`)**:
  - Added **Screen-Space Reflections (SSR)**, a **1024×1024 Primary Spot-Light Shadow Map** with 3×3 PCF, and customizable **Toon Outline Ink Color**.
- **4-Wheel Raycast Vehicle Physics (ABI v5.5)**:
  - Added `vehicle_3d_create`, `vehicle_3d_step` (with native terrain heightmap integration), `vehicle_3d_get_state`, and `vehicle_3d_destroy`.
- **Cinemachine-Style 3D Camera Rig (ABI v5.5)**:
  - Added `camera_rig_3d_create`, `camera_rig_3d_update` (spring-damper follow/orbit, roll tilt, auto camera sync), `camera_rig_3d_add_trauma` (quadratic shake + FOV kick), and `camera_rig_3d_destroy`.
- **Multi-Bone Chain IK (ABI v5.5)**:
  - Added `ik_solve_fabrik_3d` (FABRIK solver supporting up to 32 joints).
- **Dynamic Atmosphere & Weather (ABI v5.5)**:
  - Added `set_time_of_day_3d` (`GeaiTimeOfDay3D` / `GeaiAtmosphereOut3D` — 24h solar arc + 7 weather presets auto-syncing `Skybox3D`, `DirectionalLight3D`, and `Fog3D`).
- **Audio Bus DSP (ABI v5.5)**:
  - Added `audio_set_bus_lowpass` (per-bus Biquad low-pass filter for underwater and occlusion muffling).

### Fixed — Parity & Reliability
- **`geai_agent capabilities`**: Now reports `10.5.0` / `5.5` with all 32 CLI commands and all 150 ABI v5.5 callbacks.
- **Polyglot SDK Parity**: Synced Python SDK (`examples/python/geai.py`) `module_run()` parity (`window`, `context_window`, `record_inputs`, `replay_inputs`, `export_wav`) and C# SDK version comments.
- **Studio Parallel Test Stability**: Added atomic Windows file-rename retry in `geai_studio_lib` (`files.cpp`) and an isolated temp dir in `test_studio` eliminating parallel `-j 4` flakes.
- **Tests**: **119 Debug + 119 Release = 238 CTests** (including `test_abi_v55`), zero warnings, zero CRT memory leaks, zero third-party dependencies.

## [10.4.0] - 2026-12-31

### Added — ABI v5.4 (138 Host Callbacks, 10 New), 3-Cascade CSM, AgX/DoF/Sun Shafts, Terrain Collider, Extended Joints, 3D Particle Emitters & 236 CTests
- **DX11 3-Cascade CSM + AgX + Depth-of-Field + Volumetric Sun Shafts**:
  - **3-Cascade Directional Shadow Map Atlas (`3072×1024`)**: Added `ShadowConfig3D::cascade_count` with texel-snapped nested cascades and per-tile 3×3 PCF.
  - **`set_post_process_v3` (`GeaiPostProcessV3`)**: Added **AgX / ACES / Neutral** tonemapping (`GeaiTonemapMode`), depth-based 8-tap bokeh **Depth-of-Field (DoF)**, and 12-tap radial **Volumetric Sun Shafts (God-Rays)**.
- **3D Physics Terrain Collider, CCD, Kinematic, Gravity Scale, Extended Joints & 1-Call Debug Draw (ABI v5.4)**:
  - `physics_3d_set_terrain` (binds `create_terrain_3d` heightmap directly as a live 3D physics collider with bilinear height/normal bounce & friction).
  - `physics_3d_set_body_flags` (`is_kinematic` moving platforms, `enable_ccd` swept anti-tunneling, per-body `gravity_scale`).
  - `physics_3d_add_joint_ex` (`GeaiPhysicsJoint3DEx`: **Fixed**, **Hinge** with axis/limits/motor, **Slider** prismatic rail with limits/motor).
  - `physics_3d_debug_draw` (1-call collider, joint & contact wireframe overlay).
- **Persistent 3D Particle Emitter System (`GEAI_MODULE_API_VERSION == 5u`, `GEAI_MODULE_ABI_MINOR == 4u`, 5 new callbacks)**:
  - Added `particle_3d_create_emitter`, `particle_3d_update_emitter`, `particle_3d_burst`, `particle_3d_step`, and `particle_3d_destroy_emitter` — deterministic SoA/xorshift32 emitters supporting continuous emit rate, cone spread, gravity, color/size over lifetime, billboard particles, and spinning 3D mesh debris particles.
- **Tests**: **118 Debug + 118 Release = 236 CTests**.

## [10.3.0] - 2026-12-31

### Added — ABI v5.3 (128 Host Callbacks, 14 New), DX11 AAA Visual Upgrades, SDK Parity & 234 CTests
- **DX11 AAA Visual Upgrades**:
  - **Hemisphere Sky/Horizon/Ground IBL + Fresnel Specular Sky Reflection** in `kMesh3DPS` (driven by `Skybox3D` or neutral studio sky defaults).
  - **True Inverted-Hull Back-Face Toon Outline Pass** (`D3D11_CULL_FRONT` + normal extrusion when `GEAI_SHADING_TOON` & `outline_width > 0`).
  - **Upgraded 3D Water Shader** (Schlick Fresnel sky reflection, sun specular glint, backlit crest glow, and animated wave-crest foam).
- **ABI v5.3 Host Callbacks (`GEAI_MODULE_API_VERSION == 5u`, `GEAI_MODULE_ABI_MINOR == 3u`, 14 new nullable callbacks, 128 total)**:
  - **Multi-Viewport / Split-Screen 3D**: `set_viewport_3d(x, y, w, h)` (`0,0,0,0` resets to full framebuffer).
  - **Procedural 3D Heightmap Terrain**: `create_terrain_3d` (`GeaiTerrainConfig3D` -> returns `terrain_id` & `mesh_id`), `terrain_3d_sample_height` (bilinear height + surface normal).
  - **3D Catmull-Rom Splines**: `spline_3d_create`, `spline_3d_sample` (position + unit tangent), `spline_3d_destroy`.
  - **Two-Bone 3D IK Solver**: `ik_solve_two_bone_3d` (`GeaiTwoBoneIkResult3D`).
  - **3D Physics Forces, Velocity & Teleport**: `physics_3d_get_body_vel`, `physics_3d_set_body_pos`, `physics_3d_add_force`, `physics_3d_add_torque`.
  - **Procedural Material Foley SFX & 3D Reverb Zones**: `emit_sfx_material_3d` (`GEAI_MAT_SFX_WOOD/GLASS/METAL/STONE/BOUNCE/SPLASH`), `audio_3d_add_reverb_zone`, `audio_3d_clear_reverb_zones`.
- **Polyglot SDK Parity**: Updated Python (`geai.py`), TypeScript (`geai.ts`), and C# (`GeaiAgentClient.cs`) with `level3d-validate`/`preview`/`patch`, `--trace-out`, and `asset-gen-3d --mesh-json --preview-out`.
- **Tests**: **117 Debug + 117 Release = 234 CTests**.

## [10.2.0] - 2026-12-31

### Added — ABI v5.2 (114 Host Callbacks, 18 New), Phase A Tooling, 3D Physics/Rendering/Audio/UI Upgrades & 232 CTests
- **Phase A Integrations**:
  - **Contrast Adaptive Sharpening (CAS)**: Added `PostProcessConfig::sharpen_strength` and `set_post_process_sharpen`.
  - **Chrome Trace Export**: Added `geai/trace_export.hpp` and `--trace-out <file.json>` on `module-run` and `benchmark`.
  - **Declarative 3D Level Format & CLI (32 total commands)**: Added `geai/level_3d.hpp`, `level3d-validate`, `level3d-preview`, and `level3d-patch`.
  - **Procedural 3D Mesh Recipes & Turntable Previews**: Added `geai/procedural_mesh_3d.hpp` and `asset-gen-3d --mesh-json <recipe.json> --preview-out <turntable.png> --size N`.
- **ABI v5.2 3D Engine Upgrades (`GEAI_MODULE_API_VERSION == 5u`, `GEAI_MODULE_ABI_MINOR == 2u`, 18 new nullable callbacks)**:
  - **Geometry & Instancing**: Added 4 built-in primitives (`GEAI_MESH_CONE=4`, `CAPSULE=5`, `TORUS=6`, `WEDGE=7`), `update_mesh_3d` (dynamic vertex/index updates), and `emit_mesh_3d_instanced` (GPU instanced rendering + instanced shadow casters).
  - **Lighting, VFX & Decals**: Added `set_directional_light_3d` (standalone sun light independent of skybox), `emit_billboard_3d_ex` (roll rotation, sprite-sheet UV rect, soft edge fade), `emit_decal_3d_ex` (oriented normal decals for walls/slopes/ceilings), and `emit_trail_3d` (camera-facing 3D ribbon trails).
  - **3D Physics**: Upgraded rotated box collision to OBB-aware 15-axis SAT; added `physics_3d_set_body_material` (friction/restitution), `physics_3d_set_body_filter` (`layer_mask`/`collide_mask`/`is_trigger`), `physics_3d_add_joint` / `physics_3d_remove_joint` (Distance & Spring joints), `physics_3d_raycast_all`, and `physics_3d_sphere_cast`.
  - **3D Camera, Rounded UI & 3D Audio**: Added `camera_is_aabb_visible_3d` (6-plane frustum culling), `camera_spring_arm_3d` (TPS wall-avoidance camera probe), `emit_ui_rounded_rect`, `emit_ui_circle` (progress arcs/rings), `update_wav_voice_3d_ex` (Doppler pitch shift + occlusion attenuation), and `set_post_process_sharpen`.
- **Tests**: **116 Debug + 116 Release = 232 CTests**.

## [10.1.0] - 2026-12-31

### Added — ABI v5.1 (96 Host Callbacks), 3D Rigid-Body Dynamics, PBR v3/Toon Shading, Styled HUD Text & QA/DX Upgrades
- **3D Rigid-Body Physics (ABI v5.1)**: Added `physics_3d_get_body_rot`, `physics_3d_set_body_rot`, `physics_3d_get_body_ang_vel`, `physics_3d_set_body_ang_vel`, `physics_3d_apply_impulse_at_point`, `physics_3d_set_body_sleeping`, `physics_3d_is_body_sleeping`, and `physics_3d_poll_contacts` (`GeaiPhysicsContact3D`).
- **Render & Stylized Shading (ABI v5.1)**: Added `world_to_screen_3d` (3D→2D HUD projection) and `emit_mesh_3d_pbr_v3` (`GeaiMesh3DMaterialExt`: `uv_scale`/`uv_offset` tiling, `GEAI_SHADING_PBR` / `GEAI_SHADING_TOON` cel-shading+outline / `GEAI_SHADING_UNLIT`).
- **UI / HUD & Text (ABI v5.1)**: Added `measure_text`, `emit_text_ex` (`GeaiTextStyle`: left/center/right alignment, 8-way outline, drop shadow), and `emit_ui_image` (textured HUD layer).
- **QA & DX**: Added structured `anomaly_details` (`tick`, `callback`, `reason`) in `module-run`/`qa-gate`/`test-scenario`, full keyboard/mouse (`keys`, `mouse_x/y`, `lmb`/`rmb`) support in `smoke.scenario.json`, and automatic MSVC `vcvars64.bat` detection in `geai_agent build-game`.

## [10.0.1] - 2026-12-29

### Fixed — Audit Hardening, Security Fixes, Build/CI/SDK Fixes & ABI v5.0 Sync
- **Upstream v10.0.1 Bugfix Pass**: Resolved 18 audited bugs across HLSL shaders, ABI callbacks, showcase games, QA CLI, SDKs (`--trace <file>` in Python/TS, expanded `ModuleRunAsync` flags in C#), CI (`cyber_arena` golden parity), and release workflow (`arch: x64`).
- **Security Audit Remediation (Findings 1–7)**: Hardened `gltf.hpp`, `pak_archive.hpp`, `http_winhttp.cpp`, `agent_common.cpp`, `cmd_assets.cpp`, `host_bridge_assets.cpp`, `host_bridge_audio_io.cpp`, and `examples/csharp/GeaiNative.cs`; added `test_agent_cli_security` regression suite.
- **SRP Modularization**: Split 4 largest C++ monoliths into focused single-responsibility modules (`dx11_renderer*`, `host_bridge*`, `cmd_runtime*`, `cmd_assets*`).
- **Build, CI, SDK & Docs Fixes**:
  - `debug-asan`: stripped `/RTC1` under MSVC ASan, added `debug-asan` test preset & CI matrix entry, linked `geai_sanitizers` to all 5 gameplay/test DLLs, guarded custom CRT/operator overrides under `__SANITIZE_ADDRESS__`.
  - Release & CRT: kept `geai.dll` static CRT (`/MT`/`/MTd`) consistently regardless of `GEAI_BUILD_TESTS`, gated DX11-only CTests under `if(WIN32)`, added explicit `ole32`/`windowscodecs` (Win32) and `Threads::Threads`/`${CMAKE_DL_LIBS}` (POSIX) link libs, expanded `tools/package_release.ps1` (`geai.lib`, `engine/include/geai/`, showcase `*_module.cpp` / `*_state.hpp` / `systems/*.cpp`, `CHANGELOG.md`), and hardened `release.yml` (timeout, ZIP verification, `workflow_dispatch` artifact upload).
  - Tests & CI: enabled leak checking & hard DX11 init failure in `test_v62_glb_vfs`, added `min_meshes_3d` to `apex_horizon`/`cyber_arena` smoke scenarios, added `permissions: contents: read` and 120-tick `playtest-bot --visual-audit` smoke to `ci.yml`.
  - SDKs: `geai.py` (stderr drain thread, pipe cleanup, `RenderConfig` support, removed `assert`), `geai_gym.py` (exception-safe `reset(seed=...)`), `geai.ts` (`pak` option, JSON-RPC `id` response correlation, `try/finally` in `quit()`), `GeaiAgentClient.cs` (kill process tree on caller cancellation, async stderr drain, stale `_process` disposal, `SemaphoreSlim` `SendAsync` lock).
  - Docs synced to **v10.0.1 / ABI v5.0** (`GEAI_MODULE_API_VERSION == 5`, `struct_size`, `abi_minor`, `GEAI_HOST_HAS`, 83 callbacks, 77 headers, `1×3` multi-cam, `session_*` daemon commands, `golden_hills.json`).

## [10.0.0] - 2026-12-29

### Added — ABI v4.11, DX11 3D Spot Lights, 2-Level HDR Bloom & Skinned `cyber_arena`
- **ABI v4.11 Host Callbacks**: `emit_spot_light_3d` (`GeaiSpotLight3D`, up to 16 Cook-Torrance GGX cone lights with inner/outer falloff), `physics_3d_add_capsule`, `character_3d_move_and_slide` (`GeaiCharMoveResult3D`: gravity, wall-sliding, ceiling stop, auto step-up), and `blend_glb_animations` (smooth bone-matrix crossfade with 3×3 orthonormalization).
- **DX11 Renderer v10.0**: 2-level multi-mip HDR Bloom pyramid (half-res + quarter-res ping-pong Gaussian/Kawase composite) and 3D spot-light shading.
- **Showcase Upgrade**: Upgraded `cyber_arena` to an articulated 6-bone GPU-skinned cyber-mech hero (`emit_mesh_3d_skinned_pbr_v2`), capsule character controller, and dynamic arena spotlights.

## [9.1.0] - 2026-12-29

### Fixed — Runtime/QA Fixes, Full Polyglot SDK Parity & Installer
- Fixed 7 audited runtime/QA bugs.
- Achieved full C# (`GeaiAgentClient.cs`), TypeScript (`geai.ts`), and Python (`geai.py`) CLI/daemon SDK parity, added `tools/install.ps1` PATH installer, and expanded CI visual QA checks.

## [9.0.0] - 2026-12-28

### Added — ABI v4.10, `get_last_error`, Live Entity Inspector, DX11 Shaders & ASan Preset
- **ABI v4.10**: Added structured `get_last_error` host callback and expanded deduplicated `pixel_art`-aware texture cache to 1024 slots.
- **DX11 Renderer v9.0**: Upgraded Gerstner water, height+exponential atmospheric fog, `ddx`/`ddy` normal-reconstructed SSAO, and 9-tap bloom.
- **Tooling & QA**: Added `playtest-bot` coverage heatmap export, F2 live **Entity Inspector** with live hot-reload, C# `GeaiAgentClient.cs`, `apex_horizon` 3D NavMesh integration, `debug-asan` CMake preset, and CI Visual QA workflow.

## [8.1.0] - 2026-12-28

### Added — ABI v4.8/v4.9, Mipmaps/16× Aniso, Alpha Sort, Rotated PCF Shadows & 3D NavMesh
- **ABI v4.8**: Added `emit_mesh_3d_skinned_pbr_v2` for GPU-skinned PBR v2 meshes.
- **ABI v4.9**: Added live 3D NavMesh (`nav_3d_clear`, `nav_3d_add_poly`, `nav_3d_find_path`), sphere/remove 3D physics callbacks (`physics_3d_add_sphere`, `physics_3d_remove_body`), and 3D screen-to-ray picking (`camera_screen_to_ray_3d`).
- **DX11 Renderer v8.1**: Full mipmaps + 16× anisotropic filtering, back-to-front alpha 3D sort, camera-prioritized 64 dynamic lights, zero-alloc frame path, rotated Gaussian PCF soft shadows, and GPU timestamp profiling.

## [8.0.0] - 2026-12-28

### Added — ABI v4.7, `build-game`, Closed-Loop `playtest-bot`, RL Gym & Release Workflow
- **ABI v4.7**: Dynamic 3D rigid-body physics callbacks (`physics_3d_add_dynamic_box`, `physics_3d_step`, `physics_3d_get_body_pos`, `physics_3d_set_body_vel`).
- **CLI, QA & RL**: Added `geai_agent build-game`, closed-loop persona-driven `playtest-bot`, stateful `session_*` JSON-RPC daemon REPL, English blueprint suite, `examples/python/geai_gym.py` (`GeaiVectorEnv`), and `.github/workflows/release.yml` (followed by `v8.0.1` template/daemon/2D-bot fixes).

## [7.0.0] - 2026-12-27

### Added — Phases 1–6 Runtime ABI v4.5/v4.6, AI-Vision Inspection, Procedural 3D/SFX & 109 CTests
- **Phase 1 — Full Input, Window Control, Audio Voices/Buses & Sandboxed Save/Load (ABI v4.5)**:
  - Exposed `GeaiInputState` (256-key `keys`/`keys_pressed`, raw `mouse_dx`/`mouse_dy`, gamepad dual-stick/trigger analogs, UTF-32 `WM_CHAR` text input) and `GeaiWindowInfo` (`framebuffer_w/h`, `is_fullscreen`, `cursor_locked`, `vsync`, `render_alpha`) on `GeaiHostContext`.
  - Wired host window-control callbacks (`set_cursor_locked`, `set_window_title`, `set_fullscreen`, `set_vsync`, `request_quit`), voice/bus audio control (`play_wav_voice`, `stop_wav_voice`, `update_wav_voice_3d`, `set_audio_bus_volume`), and traversal-proof atomic `save_write` / `save_read` (strict alphanumeric/`_`/`-` slot validation, 16 MiB cap, `.tmp` rename).
- **Phase 2 — AI-Vision Set-of-Mark (`--som`), Multi-Camera (`--multi-cam`) & Semantic Entity Telemetry (ABI v4.6)**:
  - Added `report_entity_meta` (`GeaiEntityMeta`) and `serialize_entities_meta_json()` for structured live entity telemetry.
  - Added `--som` / `--som-json <file.json>` Set-of-Mark visual/JSON entity bounding-box annotation and `--multi-cam` 2×2 multi-angle inspection sheet capture in `geai_agent module-run`.
- **Phase 3 — Procedural 3D Mesh & Sound Effect Generators (`geai_agent` 28 Commands)**:
  - `geai_agent asset-gen-3d <out.glb> --kind <tree|rock|pillar|crate|ship|turret|building>`: Zero-dependency procedural `.glb` 3D mesh generator.
  - `geai_agent sfx-gen <out.wav> --kind <laser|explosion|jump|pickup|hit|footstep|engine|ambient> [--duration S]`: Zero-dependency procedural RIFF `.wav` sound synthesizer.
- **Phase 4 — Live 3D Physics/Raycast, Immediate UI Widgets & InputMap Runtime (ABI v4.6)**:
  - Wired host 3D physics world callbacks: `physics_3d_clear`, `physics_3d_add_box`, `physics_3d_raycast`, `physics_3d_sphere_overlap`.
  - Wired immediate-mode interactive UI widgets (`ui_button`, `ui_slider`) and declarative `input_map.json` runtime (`load_input_map`, `is_action_down`).
- **Phase 5 — DX11 PBR v2 & 3D/2D Wireframe Debug Gizmos (ABI v4.6)**:
  - Added `emit_mesh_3d_pbr_v2` (`GeaiMesh3DPbrV2Instance` with emissive texture map, `alpha_mode` Opaque/Mask/Blend, `alpha_cutoff`, `double_sided`) and debug gizmos (`emit_line_3d`, `emit_sphere_wire_3d`, `emit_line_2d`).
- **Phase 6 — End-to-End Runtime ABI Test, CLI CTests & Honest Architecture Docs**:
  - Added `tests/test_v70_runtime_abi.cpp` (`test_v70_runtime_abi`) plus 4 CLI CTests (`agent_asset_gen_3d`, `agent_sfx_gen`, `agent_som_apex_horizon`, `agent_multicam_apex_horizon`) -> **109 CTests** total.
  - Synced `CMakeLists.txt` (`VERSION 7.0.0`), `README.md`, `AI_CONTEXT.md`, and `CHANGELOG.md` with clear separation between Wired Runtime Systems and Header-Only C++20 Libraries.

## [6.2.0] - 2026-12-26

### Added & Fixed — ABI v4.4 Full glTF 2.0 Scene/Anim Runtime, Core Bugfixes & 104 CTests
- **ABI v4.4 Full glTF 2.0 Runtime Scene Loader (`module_api.h`, `host_bridge.hpp/cpp`)**:
  - `load_glb_scene(user, path_utf8, &GeaiGlbSceneInfo)`: Loads full PBR `.glb` scenes from disk or mounted `.gpak` VFS, auto-uploads embedded PNG/JPEG textures (`albedo_tex_id`, `normal_tex_id`, `orm_tex_id`), registers static & GPU-skinned meshes, and reports bounds/bone/anim counts.
  - `sample_glb_animation(user, scene_id, anim_index, time_sec, loop, out_bone_matrices_16, max_bones)`: Evaluates TRS keyframe channels with shortest-path quaternion slerp and `inverseBindMatrices` multiplication directly into GPU skinning matrices.
- **Forensic Core Header Bugfixes**:
  - `camera_i18n.hpp`: Fixed integer modulo-by-zero in `BasicFrameProfiler::at()` when `count_ == 0`.
  - `character_joints.hpp`: Fixed jump failure when `jump_buffer_time <= 0.0f`.
  - `behavior_ai.hpp`: Fixed signed `i32` overflow on indefinite `Repeater` nodes and `NaN`/`Inf` propagation in `UtilityScorer::score_action()`.
  - `gltf.hpp`: Upgraded `build_test_pbr_skinned_glb()` to embed a real decodable 69-byte 1×1 PNG.
- **End-to-End Integration Testing**: Added `test_v62_glb_vfs` CTest exercising `.gpak` VFS PNG + glTF 2.0 scene loading, keyframe animation sampling, and DX11 skinned shadow + PBR rendering (**104 / 104 Debug & Release CTests = 208 / 208**).

## [6.1.0] - 2026-12-26

### Added & Fixed — DX11 Render Polish, SDK v6.1 Parity & 103 CTests
- **DirectX 11 Renderer Polish (v6.0.1 + v6.1.0)**:
  - **Camera Frustum Culling** for 3D static/instanced/skinned meshes.
  - **Skinned Mesh Directional Shadow Casting** in the 1024×1024 `D32_FLOAT` PCF shadow pass.
  - **Emissive Texture Map Sampling** in the Cook-Torrance GGX PBR pixel shader.
- **CLI & Packaging (`geai_agent`)**:
  - Added `--pak <archive.gpak>` VFS mount flag for `module-run` and standalone distribution workflows.
  - Expanded CLI CTest coverage with `agent_qa_gate_cyber_arena`, `agent_new_game_fps3d`, and `agent_daemon_ping` (**103 / 103 CTests**).
- **Polyglot SDK P0 Fixes & v6.1 Parity**:
  - **C# (`examples/csharp/GeaiNative.cs`)**: Fixed P0 P/Invoke ABI mismatches on `geai_world_step_batch` and `geai_game_step_batch` to match `engine_api.h`, and added `StepWorldBatch` / `StepGameBatch` managed helpers.
  - **TypeScript (`examples/typescript/geai.ts`, `README.md`)**: Fixed P0 `GeaiDaemonClient.ping()` payload (`cmd: "ping"`), added `GeaiDaemonClient.exec()` / `quit()`, added `GeaiClient.playtestBot()` / `assetCook3d()`, and added `geai_api_version`, `geai_world_step_batch`, and `geai_game_step_batch` to `GEAI_FFI_SYMBOLS`.
  - **Python (`examples/python/geai.py`)**: Added zero-dependency `AgentClient` (`capabilities`, `module_run`, `qa_gate`, `playtest_bot`, `asset_cook_3d`) and persistent JSON-RPC `DaemonClient` (`ping`, `exec`, `quit`).
- **Documentation Sync**: Updated `README.md` (fixed `golden_hills.json` path, added `apex_horizon.dll` Quick Start, 64 point lights, 26 CLI commands, 103 CTests), `AI_CONTEXT.md` (ABI v4.3, v3.0–v6.1 header lookup table, `apex_horizon`), and `CMakeLists.txt` (`VERSION 6.1.0`).

## [6.0.0] - 2026-12-26

### Added — Phases A, B & C Full AAA Engine Milestone
- **Phase A — ABI v4.3 Runtime Wiring, `.gpak` VFS, Live 3D Audio/Reverb & Full glTF 2.0**:
  - Append-only ABI v4.3 callbacks in `module_api.h` & `host_bridge.cpp`: `set_post_process_v2` (SSAO + Color Grading), `set_shadow_config_3d`, `create_skinned_mesh_3d` / `emit_mesh_3d_skinned` (GPU skinning), `emit_debug_box_3d`, `destroy_texture`, `mount_pak` (transparent `.gpak` VFS fallback for `.obj`/`.glb`/`.wav`), `set_audio_listener_3d`, `play_wav_clip_ex`, `play_wav_clip_3d`, `set_audio_reverb` (live WASAPI `SchroederReverb` DSP), `emit_decal_3d`, `emit_water_3d`.
  - Full glTF 2.0 `.glb` importer (`gltf.hpp`: `load_glb_scene_memory/file`, PBR materials, embedded PNG/JPEG images, `JOINTS_0`/`WEIGHTS_0`, `skins` + `inverseBindMatrices`, keyframe `animations`) + `geai_agent asset-cook-3d`.
- **Phase B — DX11 AAA Visuals**:
  - **Procedural IBL + Split-Sum Fresnel Environment Reflection** in `kMesh3DPS`.
  - **64 Dynamic 3D Point Lights** (`kMaxPointLights3D` expanded from 8 → 64 with squared-distance culling).
  - **Projected 3D Decals** (`Decal3D` + `draw_3d_decals`) and **AAA Animated Gerstner Water Shader** (`WaterPlane3D` + `draw_3d_water` + `kWaterVS`/`kWaterPS` with Fresnel sky reflection, sun specular & crest foam).
- **Phase C — AAA Character Animation, Active Ragdoll & Autonomous Playtest Bot**:
  - **`geai/motion_matching.hpp`**: 2D Blend Spaces (`BlendSpace2D`), Root Motion Extraction, Motion Matching (`query_motion_matching`), Morph Targets / Facial Blendshapes + audio-viseme jaw driver, and `ActiveRagdollJoint` cone-twist/hinge limits + PD motor drive.
  - **`geai_agent playtest-bot`**: Autonomous persona-driven QA bot (`explorer`, `combat`, `speedrunner`) detecting soft-locks, anomalies, draw counts, and per-tick CPU performance.
- **Tests**: **100 / 100 CTests** (added `test_motion_matching`, `agent_playtest_bot_apex_horizon`, plus glTF PBR/skin/anim and DX11 IBL/64-light/decal/water tests).

## [5.0.0] - 2026-12-26

### Added — AAA Engine Architecture Milestone
- **DX11 GPU Renderer v5.0 (`gpu_renderer.hpp`, `shaders_hlsl.hpp`, `dx11_renderer.cpp`)**:
  - **Depth-Reconstructed Screen-Space Ambient Occlusion (SSAO)**: Upgraded main depth buffer to `DXGI_FORMAT_R24G8_TYPELESS` (`D24_UNORM_S8_UINT` DSV + `R24_UNORM_X8_TYPELESS` SRV) with 12-tap depth-based SSAO in `kPostCompositePS` (zero extra geometry passes).
  - **AAA Cinematic Color Grading Stack**: Added `ssao_strength`, `saturation`, `contrast`, `temperature`, `chromatic_aberration`, and `film_grain` to `PostProcessConfig` & `PostCB`.
  - **Hardware GPU Skeletal Skinning**: Added `SkinnedVertex3D`, `kMaxBones = 64`, `BonePaletteCB`, `kMesh3DSkinnedVS`, and `draw_3d_mesh_skinned()` sharing the full GGX PBR + PCF Shadow Map pixel shader.
- **6 New Zero-Dependency AAA C++20 Subsystems**:
  - **`geai/navmesh_3d.hpp`**: 3D convex-polygon `NavMesh3D`, auto-adjacency edge welding, portal A*, **Simple Stupid Funnel Algorithm** string-pulling, and deterministic **RVO Crowd Avoidance** (`step_rvo_crowd`).
  - **`geai/ai_tactical.hpp`**: 64-fact bitmask A* **GOAP** planner (`plan_goap`), Unreal-style **EQS** spatial query generators/scorers, and **AI Perception** (sight cone, hearing radius, memory decay).
  - **`geai/world_streaming.hpp`**: 6-plane Gribb-Hartmann `Frustum3D` culling, hysteresis **Mesh LOD Selector**, and cell-based **Open-World Streaming** (`WorldPartitionManager`) with per-tick load budgets.
  - **`geai/render_graph.hpp`**: Frostbite/UE5-style declarative **Render Graph / Frame Graph** with DAG compilation, cycle detection, **dead-pass culling**, transient **resource lifetime aliasing**, and Mermaid export.
  - **`geai/reflection.hpp`**: Zero-UB C++20 **Runtime Type Reflection** (`TypeRegistry`) with auto-JSON/binary serialization, range clamping, and AI-readable `schema_json()`.
  - **`geai/destruction_acoustics.hpp`**: Deterministic **Voronoi Box Fracture** (`fracture_box` + `step_debris`) and **Surface Material Acoustic Router** (8 materials + priority `ReverbZone` solver).
- **AAA Gap Analysis & Brainstorm Log**: `docs/AAA_GAP_AND_IDEAS.md`.
- **Tests**: **98 / 98 CTests** total (added `test_navmesh_3d`, `test_ai_tactical`, `test_world_streaming`, `test_render_graph`, `test_reflection`, `test_destruction_acoustics`, plus GPU SSAO/Skinning/ColorGrading tests).

## [4.0.0] - 2026-12-26

### Added — 100-Task Production Engine Milestone
- **Transactional Hot-Reload & True Parallel Batch Execution (`module_host.hpp`, `module_host.cpp`)**:
  - Atomic `persistent_state` backup/rollback around `on_hot_reload()`, transactional schedule validation in `check_and_reload_all()`, clean `init_all()` rollback on failure.
  - Multi-threaded `tick_all_parallel(ctx, jobs)` executing disjoint DAG batches via `geai::jobs::JobSystem` with deterministic event merging (bit-exact parity with `tick_all()`).
  - Real POSIX `<dlfcn.h>` (`dlopen`/`dlsym`/`dlclose`) dynamic module loading for Linux/macOS parity.
  - Per-system microsecond profiler (`SystemTiming`) + Chrome Trace / Perfetto JSON export (`export_chrome_trace_json()` + `geai_agent module-run --trace <file.json>`).
- **Persistent JSON-RPC Daemon Mode (`engine/src/agent/cmd_daemon.cpp`)**: `geai_agent daemon` serves newline-delimited JSON-RPC (`ping`, `capabilities`, `exec`, `quit`) over stdin/stdout with zero cold-start overhead.
- **Vectorized Batch RL C ABI (`engine_api.h`, `c_api.cpp`, `c_api_game.cpp`)**: `geai_api_version()`, `geai_world_step_batch()`, and `geai_game_step_batch()` stepping `N` worlds/games in parallel across `JobSystem` worker threads in one native call.
- **Live WASAPI `.wav` Post-Mix Callback (`audio_output.hpp`, `audio_output.cpp`, `cmd_runtime.cpp`)**: Zero-allocation real-time post-mix hook mixing loaded `.wav` clips directly into live `--window` WASAPI audio output.
- **3 New Production C++20 Subsystems**:
  - `geai/resource_cache.hpp` — Ref-counted, generational `ResourceCache<T>` with LRU byte/entry eviction, in-place hot-reload, and JSON telemetry.
  - `geai/prefab.hpp` — Declarative JSON `PrefabRegistry` with multi-level `"base"` inheritance, cycle detection, deep component override merging, and deterministic instantiation.
  - `geai/audio_3d.hpp` — Full 3D Spatial Audio solver (`Listener3D`, `Emitter3D`, Inverse/Linear/Exponential rolloff, constant-power azimuth panning, Doppler pitch shift, occlusion LPF).
- **Polyglot SDK v4.0 Parity**:
  - `examples/typescript/geai.ts`: Full 24-command `GeaiClient` + persistent `GeaiDaemonClient`.
  - `examples/csharp/GeaiNative.cs`: `GeaiWorldHandle`, overflow-safe `RenderRgb24`, full `HotReload` JSON diagnostics, `Save`/`Restore`/`Playtest`/`PixelToWorld`, and Batch RL P/Invokes.
  - `examples/python/geai.py`: `api_version()`, `step_world_batch()`, `step_game_batch()`.
- **Platform & Studio Robustness**: RAII clipboard guard in `window.cpp`, `conflict_checker.cpp` dual-field OR-merge, `level_editor.cpp` level-0 F7 guard, `commands.cpp` help cleanup.
- **Clean Table-Only PDF Report**: `docs/Virtual_Engine_v4_Status_and_100_Tasks.pdf`.

## [3.1.0] - 2026-12-26

### Changed — Single-Responsibility Principle (SRP) Modular Architecture
- **Refactored `engine/src/render/` (`geai_gpu`)**: Decomposed monolithic `dx11_renderer.cpp` (4,724 lines) into dedicated single-responsibility translation units with zero behavior change:
  - `shaders_hlsl.hpp` — All 18 built-in HLSL shaders (`geai::gpu::shaders`).
  - `font_atlas.hpp` / `font_atlas.cpp` — HD TrueType `Consolas` GDI font atlas & WIC PNG image decoder (`geai::gpu::detail`).
  - `mesh_builders.cpp` — `Mat4` math + procedural cube/plane/sphere/cylinder + `.obj` mesh loader.
  - `keyframe_strip.cpp` — Cross-platform PNG contact sheet encoder (`KeyframeStrip`).
  - `dx11_renderer.cpp` — Pure DirectX 11 device, target, and render pass orchestration.
- **Refactored `engine/src/agent/` (`geai_agent`)**: Decomposed monolithic `main_agent.cpp` (5,224 lines -> ~90-line pure CLI router) into focused SRP modules:
  - `agent_common.hpp` / `agent_common.cpp` — JSON escaping, file I/O, argument parsing, style resolution, and CLI usage.
  - `host_bridge.hpp` / `host_bridge.cpp` — ABI v4/v4.1/v4.2 C callbacks, `FrameCaptureBuffer`, and DX11 frame bridge.
  - `context_window.hpp` / `context_window.cpp` — Live interactive Engine Context Window overlay.
  - `cmd_runtime.cpp` — `module-run`, `render-3d-demo`, `inspect-dll`, `benchmark`, `context-dump`.
  - `cmd_assets.cpp` — `capabilities`, `style-init`, `asset-gen`, `asset-cook`, `asset-verify`, `new-game`, `scaffold`, `package`.
  - `cmd_qa.cpp` — `verify-conflicts`, `check-shader`, `diff-png`, `audit-visual`, `qa-gate`, `scene-validate`, `scene-patch`, `input-validate`, `level-validate`, `test-scenario`.

## [3.0.0] - 2026-12-26

### Added
- **DX11 3D GPU Renderer v3.0 (`dx11_renderer.cpp`, `gpu_renderer.hpp`)**:
  - **Directional 3D Shadow Mapping**: `1024×1024` `D32_FLOAT` shadow map pass (`begin_shadow_pass`/`draw_shadow_caster`/`end_shadow_pass`) with 3×3 PCF soft shadow filtering and slope-scaled bias.
  - **Procedural 3D Skybox Pass**: `set_skybox_3d` / `draw_skybox_3d` rendering Rayleigh zenith-to-horizon-to-ground atmospheric gradient with glowing sun disc and Mie halo.
  - **PBR Normal / ORM / Emissive Maps**: `draw_3d_mesh_pbr` with `Material3D` (`roughness`, `metallic`, `emissive`, `normal_scale`, `albedo_tex_id`, `normal_tex_id`, `orm_tex_id`) and screen-space cotangent-frame normal perturbation.
  - **Hardware GPU Instancing & 3D Billboard Particles**: `draw_3d_mesh_instanced` (single `DrawIndexedInstanced` call for batched props/foliage) and `draw_3d_billboards` (camera-facing alpha/additive 3D particles with depth-read-only testing).
- **ABI v4.2 Host Callbacks (`module_api.h`, `main_agent.cpp`)**: Append-only `set_skybox_3d`, `emit_mesh_3d_pbr` (with automatic consecutive GPU instancing batching), `emit_billboard_3d`, `create_mesh_3d` (procedural terrain/skinned mesh upload), `load_mesh_glb`, `load_wav_clip`, and `play_wav_clip`.
- **5 New Zero-Dependency C++20 Subsystems**:
  - **Advanced 3D Physics (`geai/physics_advanced.hpp`)**: 15-axis OBB SAT, sphere-OBB, triangle mesh / Moller-Trumbore raycast, bilinear `HeightmapCollider`, and swept Continuous Collision Detection (`sweep_sphere_aabb`, `sweep_sphere_triangle`).
  - **HD UI Layout & Interactive Widgets (`geai/ui_layout.hpp`)**: Flex row/column + Grid auto-layout solver, 9-slice panels, buttons, sliders, checkboxes, progress bars, and wheel-scrollable clipped `scroll_list`.
  - **Deterministic Rollback & State-Sync Netcode (`geai/netcode.hpp`)**: `RollbackSession` (prediction, misprediction detection, deterministic snapshot rollback & resimulation, FNV-1a desync detection) + `SnapshotInterpolator` (lerp + shortest-arc yaw wrap).
  - **Asset Packer & `.gpak` Archive (`geai/pak_archive.hpp` + `geai_agent package`)**: IEEE CRC32-verified binary `.gpak` archive writer/reader with traversal guards + one-click `geai_agent package <dll> --out <dir> [--assets <dir>]` game exporter.
  - **Cross-Platform HAL (`geai/platform_hal.hpp`)**: Zero-dependency OS/Backend detection, `SystemInfo`, `HighResClock`, RAII `DynamicLibrary` (Win32/POSIX), `PlatformPaths`, and abstract `IWindowBackend`/`IAudioBackend`/`IRenderBackend` interfaces.
- **3D Showcase Game (`games/apex_horizon/`)**: Full multi-system ABI v4.2 3D canyon rover showcase combining procedural heightmap terrain, directional shadows, golden-hour procedural skybox, PBR materials, GPU-instanced canyon rocks/spires, 3D billboard dust/nitro particles, and HD HUD.
- **100% English Blueprint Games**: Renamed all legacy Turkish blueprint `.json` files in `games/` to clean English names (`golden_hills.json`, `star_watch.json`, `crate_master.json`, `midnight_run.json`, `ghost_maze.json`, `brick_breaker.json`, `double_tennis.json`).
- **Tests**: Added `test_physics_advanced`, `test_ui_layout`, `test_netcode`, `test_pak_archive`, `test_platform_hal`, plus `apex_horizon` conflict/run/qa-gate/package CTests (**89 CTests** total).

## [2.3.0] - 2026-12-26

### Added
- **External `.wav` Audio Loader & Sample Mixer (`geai/wav_loader.hpp`)**: Strict RIFF/WAVE parser (8/16-bit PCM & 32-bit IEEE float, mono/stereo, linear resampling to 44.1 kHz) + 16-voice `SampleMixer` with pitch/pan/looping & soft clipping.
- **Asset-Cook Image Pipeline (`geai/asset_cook.hpp` + `geai_agent asset-cook`)**: Auto corner background detection & flood-fill removal with soft fringe feathering, tight alpha auto-crop with padding, and nearest/bilinear resize for ingesting external AI-generated PNG sprites cleanly.
- **3D Inverse Kinematics (`geai/ik_solver.hpp`)**: Exact analytic 2-bone IK (with pole vector for foot-planting/elbows), zero-heap `FabrikChain` multi-bone solver, and `solve_look_at_rotation` for head/turret tracking.
- **WinSock2 Non-Blocking UDP Transport (`geai/udp_transport.hpp`)**: RAII ref-counted WinSock2 non-blocking `UdpSocket` + 20-byte framed `PacketHeader` with IEEE CRC32 validation for real online multiplayer.
- **Zero-Slop Genre Game Templates (`geai/game_templates.hpp`) + Unified `geai_agent qa-gate`**: `new-game --template topdown|platformer|fps3d|racing3d` generates rich ABI v4.1 starter games with `style.json`, lights/shadows/fog, HUD, SFX, and `smoke.scenario.json`; `qa-gate` runs conflict check + determinism + scenario assertions + visual anti-slop audit in one JSON verdict.
- **Tests**: Added `test_wav_loader`, `test_asset_cook`, `test_ik_solver`, `test_udp_transport`, `test_game_templates`, and `agent_qa_gate_neon_crypt` (**80 CTests** total).

## [2.2.0] - 2026-12-25

### Added
- **6 New Zero-Dependency C++20 Production Engine Subsystems (Built in Parallel by 6 Disjoint Workers)**:
  - **3D Character Controller & Physics Constraints (`geai/character_joints.hpp`)**: `CharacterController3D` (walkable slope limit, coyote-time jump, jump buffering, step-up ledges, multi-iteration wall-slide) + `DistanceJoint`, `SpringDamperJoint`, `ConstraintSolver`, and zero-heap `VerletChain` (capes, ropes, chains).
  - **4-Wheel Vehicle Physics (`geai/vehicle.hpp`)**: `VehicleBody` with deterministic substepped 4-wheel suspension, Ackermann steering, handbrake drift slip, 6-speed automatic gearbox with hysteresis, aerodynamic drag/downforce, and nitro boost.
  - **Time-of-Day & Dynamic Weather Atmosphere (`geai/atmosphere.hpp`)**: `AtmosphereController` driving 24h solar arc, zenith/horizon sky palettes, smooth weather transitions (`Clear`, `Overcast`, `Rain`, `Storm`, `Snow`, `Fog`, `Sandstorm`), wind gusts, fog, and deterministic storm lightning.
  - **Inventory, Crafting & DAG Skill Tree (`geai/crafting_economy.hpp`)**: Slot & weight-capped `Inventory`, atomic JSON `CraftingBook` with station checks, and cycle-validated `SkillTree`.
  - **Action/Fighting Combat Frame-Data (`geai/combat_frames.hpp`)**: 32-tick rising-edge `InputBuffer`, exact `Startup`/`Active`/`Recovery` `MoveRunner` with cancel windows & once-per-swing tracking, and `resolve_hit` (`Hit`, `Blocked`, `Parried`, `Invulnerable`).
  - **Playtest Telemetry & Thermal Heatmaps (`geai/analytics.hpp`)**: `Heatmap2D` with thermal RGB24 ramp, hotspot detection & PNG export + `MatchTelemetry` (DPS, K/D, stuck-time ratio, economy flow, JSON export).
- **Tests**: Added 6 new CTest suites (`test_character_joints`, `test_vehicle`, `test_atmosphere`, `test_crafting_economy`, `test_combat_frames`, `test_analytics`) -> **74 CTests** total.

## [2.1.0] - 2026-12-25

### Added
- **Cook-Torrance GGX PBR 3D Shader (`dx11_renderer.cpp`)**: Upgraded DX11 3D lighting to GGX microfacet specular distribution + Schlick Fresnel rim + sky/ground hemisphere ambient + ground contact ambient occlusion.
- **3D Heightmap Terrain, Biome Coloring & Prop Scatter (`geai/terrain.hpp`)**: Deterministic fBm terrain grid with optional radial island falloff, exact bilinear `sample_height` & central-difference `sample_normal`, slope/altitude biome mesh generation, and deterministic foliage/rock `scatter_props`.
- **3D Splines & Trigger Volumes (`geai/splines_triggers.hpp`)**: Centripetal/uniform Catmull-Rom `Spline3D` with analytic tangents and arc-length constant-speed sampling, Cubic Bezier evaluation, and deterministic `TriggerWorld` (`Box`/`Sphere`, `Enter`/`Stay`/`Exit` edge events + bitmask filtering).
- **2D Quadtree & 3D BVH Broadphase (`geai/spatial.hpp`)**: Flat index-based `Quadtree2D` (`query_aabb`, `query_radius`) and median-split `Bvh3D` (`query_aabb`, slab `raycast`) returning sorted deterministic IDs.
- **100% English-First Final Cleanup**: Replaced the last remaining hardcoded Turkish win/lose/replay banners in `game_view.cpp` (`"YOU WIN!"`, `"GAME OVER"`, `"Press Enter or R to play again"`) and cleaned up stale comments.
- **Tests**: Added `test_terrain`, `test_splines_triggers`, `test_spatial` (**68 CTests** total).

## [2.0.0] - 2026-12-25

### Added
- **Master Engine Architecture Blueprint (`docs/ENGINE_MASTER_BLUEPRINT.md`)**: Complete 22-subsystem specification comparing Unity/Unreal/Godot to Virtual Engine's AI-Agent-Native architecture.
- **6 New Zero-Dependency C++20 Engine Subsystems (Built in Parallel by 6 Disjoint Workers)**:
  - **glTF 2.0 / `.glb` Binary 3D Mesh Loader (`geai/gltf.hpp`)**: Strict bounds-checked GLB JSON/BIN parser supporting packed & interleaved attributes (`POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`), U8/U16/U32 indices, auto-normals, and `build_test_glb`; transparently supported in `geai_agent` `load_mesh_obj` for `.glb` paths.
  - **Game AI Suite (`geai/behavior_ai.hpp`)**: Fixed-capacity typed `Blackboard`, index-based `BehaviorTree` (`Sequence`, `Selector`, `Parallel`, `Inverter`, `Repeater`, `Cooldown`, `Condition`, `Action`), `UtilityScorer` response curves, and 2D/3D `steering` (`seek`, `flee`, `arrive`, `pursue`, `evade`, `wander`, Boids flocking).
  - **Skeletal Animation & Skinning (`geai/skeleton.hpp`)**: `Quat` (`slerp`/`nlerp`/`to_mat4`), 64-bone `Skeleton`, `AnimClip` keyframe sampling, crossfade pose blending, and 4-bone CPU Linear-Blend Skinning (`skin_mesh`).
  - **RPG Systems (`geai/rpg_systems.hpp`)**: Flag-gated branching `DialogueTree` + JSON loader, `QuestLog` with saturating objectives & auto-completion, deterministic `LootTable` with pity timer, and `StatSheet` with timed buffs/debuffs/DoT ticks.
  - **Real-Time Audio DSP & FM Synth (`geai/audio_dsp.hpp`)**: `BiquadFilter` (LP/HP/BP), zero-heap stereo `SchroederReverb`, `PingPongDelay`, `SoftLimiter`, and ADSR 2-operator `FmSynthVoice`.
  - **Cinemachine Camera Rig, i18n & Chrome-Trace Profiler (`geai/camera_i18n.hpp`)**: `CameraRig2D` (spring follow, look-ahead, deadzone, quadratic trauma shake, target-group framing), `CameraRig3D`, `LocaleTable` (`{var}` interpolation + fallback), and `FrameProfiler` (`chrome://tracing` JSON export).
- **Tests**: Added 6 new CTest suites (`test_gltf`, `test_behavior_ai`, `test_skeleton`, `test_rpg_systems`, `test_audio_dsp`, `test_camera_i18n`) -> **65 CTests** total.

## [1.5.0] - 2026-12-25

### Added
- **HD TrueType Anti-Aliased Font Engine (`dx11_renderer.cpp`)**: Upgraded DX11 HUD/UI typography from 5×9 bitmap pixels to a 384×240 GDI TrueType anti-aliased `Consolas` atlas with linear filtering (zero third-party deps, zero GDI handle leaks, automatic bitmap fallback).
- **GPU FXAA + 3D Blinn-Phong Specular & Fresnel Rim (`dx11_renderer.cpp`)**: Smooths 2D/3D edges in post-processing and adds dimensional specular/rim lighting to all 3D geometry.
- **4× SSAA HD Vector/SDF Art Rasterizer (`geai/vector_art.hpp`)**: Generates smooth 256×256–1024×1024 anti-aliased sprites (`hd_hero`, `hd_enemy`, `hd_orb`, `hd_tile`, `hd_crate`) and supports declarative `--vector-json <recipe.json>` recipes; `--window` defaults to 1280×720 HD and `StyleProfile::pixel_art` defaults to `false`.
- **Complete "Human -> AI-Agent Native" Toolset**:
  - **Scene Graph & Prefabs (`geai/scene.hpp`)**: UUID-addressed DAG, atomic RFC 6902 JSON patching with cycle/schema gate, transactional rollback (`scene-validate`, `scene-patch`).
  - **Declarative Materials & Central Asset Manifest (`geai/materials_assets.hpp`)**: `material.json` + `assets.manifest.json` integrity validator (`asset-verify`).
  - **Declarative Input Action Map (`geai/input_map.hpp`)**: `input_map.json` action-to-binding mapper (`input-validate`).
  - **Level Auto-Tiler & Reachability Gate (`geai/level_kit.hpp`)**: 4-bit cardinal wall auto-tiling + shortest-path spawn-to-goal reachability verifier (`level-validate`).
  - **Declarative Sequencer & Automated Scenario QA (`geai/sequencer_qa.hpp`)**: Keyframe `timeline.json` evaluator + scripted playtest assertion runner (`test-scenario`, tested on `games/neon_crypt/smoke.scenario.json`).
- **Tests**: Added `test_agent_suite` + `agent_asset_gen_hd_hero` + `agent_test_scenario_neon_crypt` (**59 CTests** total).

## [1.4.0] - 2026-12-25

### Added
- **User-Configurable Art Direction & Anti-Slop Contract (`geai/style.hpp`)**: `StyleProfile` with 7 curated presets (`tactical_clean`, `pixel_art`, `noir`, `cozy_pastel`, `retro_crt`, `cyberpunk`, `custom`), full palette/post-FX/fog/game-feel controls, and configurable anti-slop QA thresholds (`quality_gate`).
- **ABI v4.1 Rich Asset, Shadow, Post-FX & Style Callbacks (`module_api.h`)**: Append-only backward-compatible `GeaiHostContext` extensions: `create_texture_rgba8`, `load_texture_png`, `load_mesh_obj`, `emit_occluder_2d` (real-time DX11 2D shadows), `set_post_process`, `set_fog_3d`, `art_style` (`GeaiArtStyle*`), `mouse_wheel`, and `GEAI_BTN_JUMP`/`INTERACT`/`PAUSE`.
- **5 New Agent CLI Tools (`geai_agent`)**:
  - `capabilities` — compact JSON discovery of every engine capability, callback, preset, and anti-slop gate.
  - `style-init <out.style.json> [--preset <name>]` — generates user-editable art direction & QA contracts.
  - `asset-gen <out.png> --kind <brick|metal|wood|grass|water|grid|hero_sheet|enemy_sheet>` — deterministic procedural PNG texture & 4-frame pixel-art sprite sheet generator driven by `style.json`.
  - `audit-visual <image.png> [--frames N] [--style <file|preset>]` — deterministic anti-slop visual QA auditor (`BLACK_SCREEN`, `LOW_COLOR_VARIETY`, `MONOCHROME_SLOP`, `LOW_CONTRAST`, `LOW_DETAIL_PRIMITIVES`, `FROZEN_FRAMES`, 0–100 score).
  - `new-game <dir> --name <game> [--style <preset>] [--3d]` — scaffolds a complete non-slop multi-agent starter game with `style.json` and manifests.
- **`neon_crypt` User-Style & 2D Shadow Upgrade**: `lighting.cpp` now adapts ambient, camera shake, and light palette to `--style` (`ctx->art_style`) and emits real-time 2D shadow occluders for all 4 crypt pillars.
- **New Tests**: `test_style_audit` + 5 new `agent_*` CTests (**56 CTests** total).

## [1.3.0] - 2026-12-25

### Added
- **Live Interactive Engine Context Window (`F2` / `--context-window`)**: Zero-heap right-docked `geai::ui::UiContext` DX11 panel displaying live `TICK`, `HASH`, `FPS`, `CPU`/`GPU ms`, draw/light/event counts, `MemoryTracker` live/peak KB, anomaly/reload counters, and scheduled systems DAG — with clickable controls in `--window` mode (`PAUSE`/`RESUME`, `STEP +1`, `SAVE SNAP`, `RESTORE SNAP`, `HOT-RELOAD`, `SCREENSHOT`, `DEBUG HITBOX`, `HDR BLOOM`, `VOLUME` slider) and mouse-capture guard.
- **`geai_agent context-dump <dll> [--ticks N]`**: Compact low-token JSON live context snapshot for AI coding agents (`50 CTests` total).
- **English-First Engine & Adaptive Language Support (`--lang` / `GEAI_LANG`)**: Standardized all `geai_studio`, `geai_ai` (Director, LLM client, WinHTTP), Level Editor, and PlayScreen CLI/UI/error messages to clean English by default, with optional `--lang <code>` / `GEAI_LANG` language-shaping (and automatic user-language matching in the AI Director).

## [1.2.0] - 2026-12-25

### Added
- **ABI v4 `emit_ui_rect`**: Screen-space post-tonemap UI rectangle callback in `GeaiHostContext` with automatic resolution scaling (640×360 virtual space -> native framebuffer resolution) alongside `emit_text`.
- **End-to-End Replay CTests**: Added `agent_record_inputs_neon_crypt` and `agent_replay_inputs_neon_crypt` (`48 CTests` total).
- **Compact Agent Context Map**: Added `AI_CONTEXT.md` (~80 lines) for low-token lazy-loading by AI coding agents.

### Fixed
- **Aspect-Ratio & Mouse-Aim Preservation on Resize**: `cb_set_camera_2d` now preserves `target_aspect` so resizing the window never stretches rendering or snaps `mouse_world_x`.
- **Responsive HUD Scaling**: `draw_captured_ui` scales virtual 640×360 UI rects and bitmap HUD text cleanly to any `--width`/`--height` or live window size.
- **Neon Crypt Boss Hit Flash**: `hud.cpp` now consumes `kEventBossHit` via `ctx->poll_events` to flash the Boss HP bar on impact.
- **Cyber Arena Manifest Accuracy**: `player_3d` manifest now accurately declares `light` and `particles` writes.
- **Window Mode Recording Error Propagation & 3D Normals**: `--window` mode now returns non-zero if `--record-inputs` fails to write, and `append_transformed_mesh` computes inverse-transpose normals for non-uniform scale.

## [1.1.0] - 2026-12-25

### Added
- **8 Universal All-Genre C++20 Engine Pillars (Header-Only, Zero-Heap, DLL-Ready)**: `physics3d.hpp`, `particles.hpp`, `nav.hpp`, `procgen.hpp`, `anim.hpp`, `ui.hpp`, `save.hpp`, `net.hpp` (+4 CTest suites).
- **Basic-Bug Sweep**: Fixed `F12` screenshot drop on non-stepped frames, silent unmute at 0% volume, mutually exclusive `--replay-inputs`/`--fuzz-ticks`, `Cyber Arena` RMB dash + corner-pillar projectile collisions + Game Over bitmask, and `Neon Crypt` melee contact damage + Game Over lockout.

## [1.0.0] - 2026-12-25

### Added
- **Lock-Free `JobSystem` (`geai::jobs`)**: Cache-line-aligned Vyukov MPMC ring-queue work-stealing thread pool with `dispatch`, deterministic `parallel_for`, cooperative `wait`, and zero hot-path heap allocations.
- **Memory Telemetry (`geai::memory`)**: `MemoryTracker::export_memory_stats_json()` and `LinearArena::peak_used_bytes()` / `allocation_count()`.
- **Module ABI v4 (`module_api.h`, `geai_module`)**: Inter-DLL deterministic `GeaiEvent` bus (`publish_event`/`poll_events`), 3D callbacks (`set_camera_3d`, `emit_mesh_3d`, `emit_light_3d`), spatial audio (`emit_sfx_spatial`, `set_music_state`), additive blending (`GEAI_BLEND_ADDITIVE`), `MultiModuleSnapshot` save/restore, `compute_parallel_batches()`, and real 2-DLL integration & corrupt-DLL atomic rollback tests (`test_mod_a`, `test_mod_b`).
- **DirectX 11 2D/3D GPU Renderer (`geai_gpu`)**: Additive blending, procedural `SpriteAtlasBuilder`, WIC PNG texture loader, 2D ray-tested shadow occluders (`Occluder2D`), GPU timestamp timing (`gpu_frame_ms`), post-tonemap `draw_ui_rect_screen`, `Mat4` per-draw 3D transforms, `build_sphere_mesh`, `build_cylinder_mesh`, UV `.obj` loader, `Fog3D`, up to 8 dynamic `PointLight3D`s, and `draw_3d_debug_box`.
- **Spatial Audio (`geai::audio`)**: Constant-power stereo panning (`play_panned`), `compute_spatial_2d()` distance attenuation, soft-clipping limiter, and headless `--export-wav` output.
- **CLI-First Agent Tooling (`geai_agent.exe`)**: `--record-inputs`, `--replay-inputs`, `--fuzz-ticks`, `--verify-snapshot`, `diff-png`, `inspect-dll`, `benchmark`, `verify-conflicts --check-files --mermaid`, `scaffold --3d --with-shader`, XInput gamepad support, `F1` telemetry overlay, and `M`/`+`/`-` audio controls.
- **Polyglot Bindings (`geai.dll`, `engine_api.h`)**: Added `geai_game_hot_reload`, `geai_game_load_level`, `geai_game_set_variable`, `geai_blueprint_reference`, `geai_blueprint_example`, and `geai_game_poll_audio_pcm` with updated Python (`benchmark_rl.py` 64-env benchmark), TypeScript (`examples/typescript/`), and C# (`examples/csharp/`) wrappers.
- **Showcase Games**: Upgraded **Neon Crypt** (2.5D Action-Roguelike: 7 modular `systems/*.cpp` files, 4 stone pillars, Boss Phase 3 teleport + laser, spatial SFX, HDR bloom) and added **Cyber Arena 3D** (`games/cyber_arena/`: 3-system 3D Action Arena DLL).
- **Packaging & Docs**: `tools/package_release.ps1` (1.55 MB portable Windows x64 ZIP), `docs/VS2022_SETUP.md`, `docs/ARCHITECTURE.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`.

## [0.3.0] - 2026-12-24
- Hardened Module ABI v3, atomic hot-reload, PID/Unicode-safe shadow DLLs, `MultiModuleOrchestrator`, multi-pass DX11 `R16G16B16A16_FLOAT` HDR + 9-tap separable Gaussian Bloom + ACES tonemapping, GPU 5×9 bitmap text HUD, WASAPI live audio in `geai_agent --window`, and 7-file modular Neon Crypt split.

## [0.2.0] - 2026-12-24
- Initial v2 Agent-Swarm architecture: hot-reloadable C++20 DLL host, multi-agent conflict checker, DirectX 11 GPU renderer with headless PNG/KeyframeStrip capture, `geai_agent.exe`, `AGENTS.md`, GitHub Actions CI, and Neon Crypt prototype.

## [0.1.0] - 2026-12-24
- Bare-metal C++20 core (`geai_core`), custom allocators, SoA ECS with `memcpy` snapshots, deterministic SIMD 2D physics, procedural chiptune audio, declarative `geai.blueprint/1` studio (`geai_studio`), automated playtester, 7 sample games, `geai.dll` C ABI, and MIT License.
