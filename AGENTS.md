# AGENTS.md — CLI-First Agent Contract

Operational manual for **any** AI coding agent (Claude Code, Gemini CLI, Antigravity, Cursor, Codex, Aider) working in `GameEngineForAI`.

> **ZERO MCP required. ZERO extra API keys required.** Every verification, build, headless render, and multi-agent conflict check runs locally via standard CLI tools.

---

## 1. Strict Engineering Rules

- **Standard**: C++20, MSVC `/W4 /WX /permissive- /fp:precise`.
- **Quality bar**: **ZERO** warnings, **ZERO** memory leaks, **ZERO** third-party dependencies.
- **Reuse existing engine headers** under `engine/include/geai/`:
  - `types.hpp`, `memory.hpp`, `jobs.hpp`, `ecs.hpp`, `physics.hpp`, `physics3d.hpp`, `particles.hpp`, `nav.hpp`, `procgen.hpp`, `anim.hpp`, `ui.hpp`, `save.hpp`, `net.hpp`, `sprite_atlas.hpp`, `json.hpp`, `image.hpp`, `observer.hpp`, `audio.hpp`, `audio_output.hpp`, `blueprint.hpp`, `game.hpp`, `game_view.hpp`, `playtest.hpp`, `engine_api.h`, `module_api.h`, `module_host.hpp`, `gpu_renderer.hpp`, `conflict_checker.hpp`, `picture.hpp`, `window.hpp`.
- **Namespace & style**: All engine symbols live in `geai::` (C ABI in `engine_api.h` and `module_api.h` uses `extern "C"`).
- **Minimal edits**: Only touch files explicitly assigned to your task. Never edit `CMakeLists.txt` or core headers unless your task owns them.

---

## 2. v4 Hybrid Architecture (Multi-DLL Orchestrator + DX11 2D/3D)

GameEngineForAI combines four layers so 15–40 parallel agents can build rich 2D/2.5D/3D games rapidly and safely:

| Layer | Component | Responsibility |
|---|---|---|
| **Core** | `geai_core` | Bare-metal C++20 engine: `LinearArena` / pool allocators, SoA ECS with `memcpy` snapshots, deterministic 2D physics, strict JSON / RFC 6902 patch, procedural 2D spatial audio synthesizer & WAV writer, semantic observer, CPU renderer, `MemoryTracker`. |
| **Gameplay DLLs (ABI v4)** | `module_api.h` + `module_host.hpp` | Hot-reloadable C++20 gameplay modules (`GEAI_MODULE_API_VERSION == 4`) orchestrated by `MultiModuleOrchestrator`. Isolated `LinearArena` persistent state slices, deterministic cross-DLL topological `(phase, name)` scheduling, per-tick deterministic Event Bus (`GeaiEvent`, `publish_event`/`poll_events`), full `save_all_snapshots`/`restore_all_snapshots` rollback, and `compute_parallel_batches()`. |
| **GPU Renderer** | `gpu_renderer.hpp` | DirectX 11 hardware renderer: 2D/2.5D dynamic point lights, additive/alpha blending (`GeaiBlendMode`), textured quads, 3D mesh pipeline (`set_camera_3d`, `emit_mesh_3d` with built-in cube/plane/sphere/cylinder meshes, `emit_light_3d`, `Fog3D`, OBJ loader), HDR Bloom + custom HLSL shaders, HUD text, and **headless PNG frame/strip capture** for automated visual QA. |
| **Conflict Checker** | `geai_agent verify-conflicts` | Static DAG validator over `*.manifest.json` files: catches file ownership collisions, write-write/read-write hazards, dependency cycles, missing owned files (`--check-files`), event publisher/subscriber edges, and Mermaid DAG export (`--mermaid`). |

Supporting libraries:
- `geai_platform` — Win32 window, keyboard/mouse input, XInput `Gamepad`, WASAPI `AudioOutput`, WIC `load_picture`, 60 Hz `FramePacer`.
- `geai_ai` — Optional WinHTTP LLM client & director (not required for CLI-first agent workflows).
- `geai_studio_lib` — Interactive play screen, level editor (F4), and `geai_studio` CLI commands.

### ABI v4 Host Callbacks (`GeaiHostContext`)

All callbacks are nullable and must be null-checked by modules before invocation:
- **2D / HUD**: `set_camera_2d`, `emit_quad` (supports `texture_id`, UVs, `GEAI_BLEND_ALPHA` / `GEAI_BLEND_ADDITIVE`), `emit_light`, `emit_debug_box`, `emit_text`, `log_msg`.
- **3D**: `set_camera_3d` (`GeaiCamera3D`), `emit_mesh_3d` (`GeaiMesh3DInstance` with `GEAI_MESH_CUBE=0`, `GEAI_MESH_PLANE=1`, `GEAI_MESH_SPHERE=2`, `GEAI_MESH_CYLINDER=3`, `model_mat4[16]`, RGBA tint, `texture_id`), `emit_light_3d` (`GeaiPointLight3D`).
- **Audio**: `emit_sfx`, `emit_sfx_spatial(user, sfx, world_x, world_y, volume, pitch)`, `set_music_state(user, track_id, intensity)`.
- **Deterministic Event Bus**: `publish_event(event_user, &GeaiEvent)` / `poll_events(event_user, &out_events)` (cleared each tick, capped at `MultiModuleOrchestrator::kMaxEventsPerTick = 1024`). Declare `events_published` / `events_subscribed` in `GeaiSystemManifest` and `*.manifest.json`.

---

## 3. Build & Test Commands

```powershell
# Configure & build (Debug, strict /W4 /WX /permissive- /fp:precise)
cmake --preset debug
cmake --build --preset debug

# Run unit tests
ctest --preset debug --output-on-failure

# Release / Release AVX2 presets
cmake --preset release
cmake --build --preset release
```

---

## 4. CLI Reference

### 4.1 `geai_agent` (v4 Agent, Vision-QA & Swarm Gatekeeper)

| Command | Purpose |
|---|---|
| `geai_agent capabilities` | Print compact JSON listing every CLI command, ABI callback, style preset, asset generator, template, and anti-slop gate. |
| `geai_agent style-init <out.style.json> [--preset <name>]` | Create a user-editable art direction & anti-slop QA contract (`tactical_clean`, `pixel_art`, `noir`, `cozy_pastel`, `retro_crt`, `cyberpunk`, `custom`). |
| `geai_agent new-game <dir> --name <game> [--template topdown\|platformer\|fps3d\|racing3d] [--style <preset>]` | Scaffold a complete non-slop multi-agent starter game with `style.json`, ABI v4.1 module, manifest, and `smoke.scenario.json`. |
| `geai_agent asset-gen <out.png> [--kind hd_hero\|hd_enemy\|hd_orb\|hd_tile\|hd_crate\|brick\|metal\|wood\|grass\|water\|grid\|hero_sheet\|enemy_sheet] [--vector-json <recipe.json>] [--size N] [--style <preset\|file>]` | Generate deterministic 4× SSAA HD vector sprites or procedural textures driven by `style.json`. |
| `geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]` | Process external PNG sprites: auto corner background removal, tight alpha crop, and bilinear/nearest resize. |
| `geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]` | Validate asset manifest files on disk (PNG decode/dimensions, OBJ integrity/vertex caps, material JSON). |
| `geai_agent audit-visual <image.png> [--frames N] [--style <preset\|file>]` | Deterministic anti-slop visual QA auditor (`BLACK_SCREEN`, `MONOCHROME_SLOP`, `LOW_CONTRAST`, `LOW_DETAIL_PRIMITIVES`, `FROZEN_FRAMES`, 0–100 score). |
| `geai_agent scene-validate <scene.json>` / `scene-patch <scene.json> <patch.json> [--out <out.json>]` | Validate UUID scene graph DAGs and apply atomic RFC 6902 JSON patches with cycle & schema rejection. |
| `geai_agent input-validate <input_map.json>` / `level-validate <level.json>` | Validate declarative input action maps and tilemap levels (4-bit autotile + BFS spawn-to-goal reachability). |
| `geai_agent test-scenario <dll> <scenario.json>` | Run scripted input playtest scenarios and enforce draw/light/SFX/anomaly/determinism assertions. |
| `geai_agent qa-gate <dll> --manifests <dir> --scenario <file.json> [--style <preset\|file>] [--repo-root <dir>]` | All-in-one master gatekeeper combining conflict DAG + determinism + scenario assertions + visual anti-slop audit. |
| `geai_agent verify-conflicts <manifest_dir> [--check-files] [--repo-root <dir>] [--mermaid]` | Validate all `*.manifest.json` files for disjoint `owned_files`, resolved `reads`/`writes` hazards, valid phases/components, acyclic `after` ordering, and event edges. `--check-files` verifies owned files exist on disk; `--mermaid` outputs a Mermaid `flowchart LR` DAG. Exits non-zero on conflict. |
| `geai_agent module-run <dll> [dll2 ...] [options]` | Load one or more ABI v4 gameplay DLLs via `MultiModuleOrchestrator`, step fixed ticks, and capture a PNG contact strip (`--out strip.png`) or run live (`--window`). Options: `--ticks N`, `--frames K`, `--width W`, `--height H`, `--debug`, `--shader <file.hlsl>`, `--verify-determinism`, `--verify-snapshot`, `--fuzz-ticks N --seed S`, `--record-inputs <file.bin>`, `--replay-inputs <file.bin>`, `--export-wav <file.wav>`, `--profile`, `--window` (supports XInput gamepad, F1 stats overlay, F3 debug, F12 screenshot, M mute, +/- volume, live DLL & HLSL hot-reload). |
| `geai_agent diff-png <a.png> <b.png> [--out diff.png] [--threshold T]` | Compare two PNGs pixel-by-pixel, reporting `diff_pixels`, `max_channel_diff`, `mae`, and `psnr_db` as JSON. Optionally writes a red/green visual diff PNG (`--out`). Exits `0` if `mae <= threshold` (default `0.0`), else `1`. |
| `geai_agent inspect-dll <dll_path>` | Load a gameplay DLL via `ModuleHost` and print JSON with `api_version`, `module_name`, `system_count`, `manifests` (including masks, `after`, events, `owned_files`), and `conflicts` analysis. |
| `geai_agent benchmark <dll_path> [dll2 ...] [--ticks 3600]` | Run `N` headless simulation ticks without GPU/PNG overhead and output JSON with `total_ms`, `avg_us`, `p99_us`, `ticks_per_sec`, `state_hash`, and `memory_stats` (`MemoryTracker`). |
| `geai_agent scaffold <game_dir> <system_name> --phase <phase> --owner <agent> [--3d] [--with-shader]` | Generate a ready-to-compile ABI v4 system `.cpp` and matching `.manifest.json`. `--3d` emits `set_camera_3d`/`emit_mesh_3d`/`emit_light_3d` boilerplate; `--with-shader` generates a `ps_5_0` post-process `.hlsl` template and registers it in `owned_files`. |
| `geai_agent render-3d-demo [--out demo3d.png] [--width W] [--height H] [--obj mesh.obj]` | Render the DirectX 11 3D mesh + dynamic lighting + HDR Bloom verification scene headlessly to a PNG. |
| `geai_agent check-shader <file.hlsl> [--entry main] [--profile ps_5_0]` | Compile-check an HLSL shader using the D3D11/D3DCompiler toolchain with zero warnings/errors. |

### 4.2 `geai_studio` (Blueprint Games & Level Tools)

| Command | Purpose |
|---|---|
| `geai_studio check <game.json> [--json]` | Validate blueprint strictly and run automated headless playtest (exit code `1` on error). |
| `geai_studio play <game.json>` | Open the game at 60 FPS (F3 debug overlay, F4 level editor, F5 restart, F9 undo, F12 PNG screenshot). |
| `geai_studio export <game.json> [game.exe]` | Bundle a blueprint into a standalone executable (no engine, AI, or API key required). |
| `geai_studio sprite <game.json> <NAME> <picture.png> [--frames N]` | Import PNG/JPEG/BMP sprite (optional `N`-frame horizontal strip). |
| `geai_studio schema` | Print the full `geai.blueprint/1` JSON schema. |

### 4.3 `geai_cli` (Headless Core)

Core-only headless runner linking solely `geai_core`. Used for deterministic simulation checks, C ABI inspection (`engine_api.h` / `geai.dll`), and Python/RL bindings (`examples/python/geai.py`).

---

## 5. The 15–40 Sub-Agent Parallel Swarm Protocol

To build complex games in parallel without merge conflicts or silent data races, partition work using **strict file ownership + explicit ECS manifests**.

### Step 1 — Partition into Non-Overlapping Files

Assign each sub-agent a disjoint vertical slice under `games/<game_name>/`:

- `games/<game_name>/systems/<system>.cpp` — One system implementation per agent.
- `games/<game_name>/shaders/<shader>.hlsl` — Custom HLSL shaders (owned by the rendering/lighting agent).
- `games/<game_name>/levels/<level>.json` — Level data (one agent per level or world zone).
- `games/<game_name>/manifests/<system>.manifest.json` — Exactly one manifest declaring that agent's contract.

No two agents may list the same path in `owned_files`.

### Step 2 — Declare Your Manifest Contract

Every agent writes `games/<game_name>/manifests/<name>.manifest.json` matching `geai::conflict::load_manifest_directory`:

```json
{
  "name": "movement",
  "owner_agent": "agent-movement",
  "phase": "simulation",
  "reads": ["transform", "velocity", "collider"],
  "writes": ["transform", "velocity"],
  "after": [],
  "owned_files": ["games/neon_crypt/systems/movement.cpp"]
}
```

- **Valid `phase` values** (executed in order):
  `"input"`, `"ai"`, `"simulation"`, `"physics"`, `"post_physics"`, `"render"`, `"ui"`
- **Valid component names** (`reads` / `writes`):
  `"transform"`, `"velocity"`, `"collider"`, `"tag"`, `"health"`, `"light"`, `"particles"`, `"inventory"`, `"ai"`, `"camera"`, `"audio"`, `"ui"`
- **`after`**: List of manifest `name`s that must execute before this system. Any write-write or read-write overlap with another system in the same or earlier phase MUST be explicitly ordered via `after`.
- **`owned_files`**: Repo-relative paths owned exclusively by `owner_agent`.

### Step 3 — Mandatory Gatekeeper Before Merging

Before integrating any sub-agent's branch or finishing a task, run **all five** checks in order:

```powershell
# 1. Static multi-agent conflict & DAG check (must exit 0)
.\build\debug\geai_agent.exe verify-conflicts games\neon_crypt\manifests --check-files --repo-root .

# 2. Strict C++20 build (/W4 /WX /permissive- /fp:precise)
cmake --build --preset debug

# 3. Full unit test suite
ctest --preset debug --output-on-failure

# 4. Headless gameplay DLL simulation + determinism, snapshot & contact-strip gates
.\build\debug\geai_agent.exe module-run build\debug\neon_crypt.dll --ticks 180 --frames 4 --debug --verify-determinism --verify-snapshot --out strip.png
```

5. **Visual inspection**: Open `strip.png` with your own Vision / `read_file` tool and confirm:
   - Entities spawn, move, and respond across frames 1–4.
   - Dynamic lighting, particles, and HUD render cleanly with no clipping or black screens.
   - Debug bounding boxes (`--debug`) match rendered sprites/meshes.

If you edited any `.hlsl` file, also run:

```powershell
.\build\debug\geai_agent.exe check-shader games\neon_crypt\shaders\neon_crypt.hlsl
```

---

## 6. Reference Layout (`games/neon_crypt/`)

```text
games/neon_crypt/
├── neon_crypt_module.cpp          # ABI v4 DLL entry & manifest table
├── neon_crypt_state.hpp           # Shared POD persistent state & helpers
├── manifests/
│   ├── ai_boss.manifest.json      # phase: ai           | writes: ai, velocity
│   ├── movement.manifest.json     # phase: simulation   | writes: transform, velocity
│   ├── combat.manifest.json       # phase: post_physics | writes: health, audio
│   ├── inventory.manifest.json    # phase: post_physics | writes: inventory
│   ├── particles.manifest.json    # phase: render       | writes: particles
│   ├── lighting.manifest.json     # phase: render       | writes: light (owns .hlsl)
│   └── hud.manifest.json          # phase: ui           | writes: ui
├── systems/                       # One C++20 system file per manifest
└── shaders/                       # Custom HLSL shaders
```
