# Changelog

All notable changes to **GameEngineForAI** are documented in this file.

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
