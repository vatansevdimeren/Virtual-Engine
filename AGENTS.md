# AGENTS.md — CLI-First Agent Contract

Operational manual for **any** AI coding agent (Claude Code, Gemini CLI, Antigravity, Cursor, Codex, Aider) working in `GameEngineForAI`.

> **ZERO MCP required. ZERO extra API keys required.** Every verification, build, headless render, and multi-agent conflict check runs locally via standard CLI tools.

---

## 1. Strict Engineering Rules

- **Standard**: C++20, MSVC `/W4 /WX /permissive- /fp:precise`.
- **Quality bar**: **ZERO** warnings, **ZERO** memory leaks, **ZERO** third-party dependencies.
- **Reuse existing engine headers** under `engine/include/geai/`:
  - `types.hpp`, `memory.hpp`, `ecs.hpp`, `physics.hpp`, `json.hpp`, `image.hpp`, `observer.hpp`, `audio.hpp`, `blueprint.hpp`, `game.hpp`, `game_view.hpp`, `playtest.hpp`, `module_api.h`, `gpu_renderer.hpp`, `conflict.hpp`.
- **Namespace & style**: All engine symbols live in `geai::` (C ABI in `engine_api.h` and `module_api.h` uses `extern "C"`).
- **Minimal edits**: Only touch files explicitly assigned to your task. Never edit `CMakeLists.txt` or core headers unless your task owns them.

---

## 2. v2 Hybrid Architecture

GameEngineForAI v2 combines four layers so agents can build rich 2D/2.5D/3D games rapidly and safely:

| Layer | Component | Responsibility |
|---|---|---|
| **Core** | `geai_core` | Bare-metal C++20 engine: `LinearArena` / pool allocators, SoA ECS with `memcpy` snapshots, deterministic 2D physics, strict JSON / RFC 6902 patch, procedural audio synthesizer, semantic observer, CPU renderer, conflict checker. |
| **Gameplay DLLs** | `module_api.h` | Hot-reloadable C++20 gameplay modules compiled as standalone `.dll`s. Reload without restarting the host; deterministic fixed-tick stepping and snapshot rollback. |
| **GPU Renderer** | `gpu_renderer.hpp` | DirectX 11 hardware renderer: 2D/2.5D dynamic point lights, 3D mesh pipeline, custom HLSL shaders, and **headless PNG frame/strip capture** for automated visual QA. |
| **Conflict Checker** | `geai_agent verify-conflicts` | Static DAG validator over `*.manifest.json` files: catches file ownership collisions, write-write hazards, read-write hazards, and dependency cycles before merging parallel agent work. |

Supporting libraries:
- `geai_platform` — Win32 window, input, XInput gamepad, WASAPI audio, 60 Hz frame pacer.
- `geai_ai` — Optional WinHTTP LLM client & director (not required for CLI-first agent workflows).
- `geai_studio_lib` — Interactive play screen, level editor (F4), and `geai_studio` CLI commands.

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

### 4.1 `geai_agent` (v2 Agent & Swarm Gatekeeper)

| Command | Purpose |
|---|---|
| `geai_agent verify-conflicts <manifest_dir>` | Validate all `*.manifest.json` files for disjoint `owned_files`, resolved `reads`/`writes` hazards, valid phases/components, and acyclic `after` ordering. Exits non-zero on conflict. |
| `geai_agent module-run <dll> --ticks 180 --frames 4 --debug --out strip.png` | Load a hot-reloadable gameplay DLL headlessly, step it for `N` fixed ticks, capture `K` evenly-spaced frames (with optional `--debug` overlay) into a single PNG contact strip. |
| `geai_agent render-3d-demo --out demo.png` | Render the DirectX 11 3D mesh + dynamic lighting verification scene headlessly to a PNG. |
| `geai_agent check-shader <file.hlsl>` | Compile-check an HLSL shader using the D3D11/D3DCompiler toolchain with zero warnings/errors. |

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
.\build\debug\geai_agent.exe verify-conflicts games\neon_crypt\manifests

# 2. Strict C++20 build (/W4 /WX /permissive- /fp:precise)
cmake --build --preset debug

# 3. Full unit test suite
ctest --preset debug --output-on-failure

# 4. Headless gameplay DLL simulation + contact-strip capture
.\build\debug\geai_agent.exe module-run build\debug\neon_crypt.dll --ticks 180 --frames 4 --debug --out strip.png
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
├── manifests/
│   ├── ai_boss.manifest.json      # phase: ai           | writes: ai, velocity
│   ├── movement.manifest.json     # phase: simulation   | writes: transform, velocity
│   ├── combat.manifest.json       # phase: post_physics | writes: health, audio
│   ├── inventory.manifest.json    # phase: post_physics | writes: inventory
│   ├── particles.manifest.json    # phase: render       | writes: particles
│   ├── lighting.manifest.json     # phase: render       | writes: light (owns .hlsl)
│   └── hud.manifest.json          # phase: ui           | writes: ui
├── systems/                       # One C++20 system file per manifest
├── shaders/                       # Custom HLSL shaders
└── levels/                        # Level JSON definitions
```
