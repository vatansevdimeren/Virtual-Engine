# GameEngineForAI

A bare-metal, data-oriented **C++20 game engine with a built-in AI game director**. You describe a game, the AI asks a few questions, writes the game as native engine data, the engine validates it and plays it by itself until it works, and then opens it in a 60 FPS window where you can keep changing it by asking.

No MCP server, no plugins, no SDK, no third-party library: the engine talks HTTPS to your own AI service (or a local model) through WinHTTP.

## Quick Start

1. Build (see below).
2. Connect an AI, one of these is enough:
   - environment variable `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` / `GEMINI_API_KEY` (these two also need a model: `GEAI_MODEL` or `--model`)
   - a local Ollama server, which is used automatically if there is no key; other servers with the OpenAI chat API, such as LM Studio, work with `--provider ollama --base-url http://localhost:1234`
   - a file `geai.config.json` in the current folder or next to the program (it is in `.gitignore`):

     ```json
     {"provider": "anthropic", "api_key": "...", "model": "claude-opus-5-6"}
     ```
3. Make a game:

   ```powershell
   .\build\release\geai_studio.exe new "bana altın toplanan bir platform oyunu yap"
   ```

Playing needs no AI:

```powershell
.\build\release\geai_studio.exe play games\altin_tepeler.json
```

| Sample in `games/` | Shows |
|---|---|
| `altin_tepeler.json` | platformer with three levels, sprites, moving platforms |
| `hayalet_labirenti.json` | maze seen from above, ghosts that find their way |
| `yildiz_nobeti.json` | space shooter with waves and a saved record |
| `tugla_kirmaca.json` | brick breaker |
| `kasa_ustasi.json` | crate puzzle, moves from cell to cell |
| `cift_tenis.json` | tennis for two at one keyboard |
| `gece_yarisi.json` | car race against the clock, three laps |

| Command | |
|---|---|
| `new ["wish"] [--out file] [--no-play]` | interview, design for approval, build, test, repair, save, play |
| `new --design file.json` | continues with a design that was saved because the connection failed; no questions |
| `play file.json` | play; ask for changes while playing |
| `export file.json [game.exe]` | one program with the game inside, for people without the engine, an AI, or a key |
| `sprite file.json NAME picture.png [--frames N]` | gives a thing in the game the look of a picture (PNG, JPEG, BMP); N frames side by side become an animation |
| `check file.json [--json]` | validate and play automatically; exit code 1 on errors |
| `models`, `config` | models of the connected service; the connection in use (never the key) |
| `schema` | the complete blueprint format |

Keys: arrows/WASD move, Space jumps, X/J/left mouse fires, E/C is the action; a gamepad works too. With two players, the first has WASD, Space, F and E, the second the arrows, right Ctrl and Enter.

| Key | |
|---|---|
| Tab | ask the AI for a change |
| F9 / F2 | undo the change, back to the exact moment before / save |
| F5 / F11 | restart / full screen |
| F4 | edit the level with the mouse, see below |
| F3 / F12 | debug view (boxes, speeds, numbers) / picture as PNG |
| M, +, - | sound off and on, louder, quieter |
| Esc, F1 | pause and help; cancels a running request |

**Level editor (F4).** No AI needed. The game waits while you change its levels:

| | |
|---|---|
| left click | on a free place: put down the chosen thing (hold the button to paint tiles); on a thing: choose it, or drag it elsewhere |
| right click, Delete | remove the thing under the pointer |
| mouse wheel, Q / E | what to put down |
| 1 2 / 3 4 | narrower, wider / lower, higher |
| arrows, + - | look around, closer or farther away |
| G | grid of 0.5, 0.1 or 1 |
| F7 / F8, N | previous / next level, new level (a copy of this one, added at the end) |
| F9 | undo, step by step |
| F4 or Esc | done: the level starts again with the changes; F9 in the game takes all of them back, F2 saves |

Every step is checked: a change that would break the game, such as a level without a player, is refused with a reason.

Files next to a game: `<name>.kayit.json` holds the variables listed in `"save"` (records) and, with `"continue"`, the level that was reached, `<name>_resim.png` the picture, and `<name>_kurtarma.json` changes that were not saved when the program was closed.

## What a Game Can Contain

`geai_studio schema` prints all of it; the AI gets the same text.

- **Views**: from the side with gravity, or from above. The camera follows, stands still, goes from room to room, or scrolls by itself.
- **Players**: platformer (double jump, wall jump, dash, ladders), top-down, vehicle, grid; one or two at a keyboard.
- **Things**: solids, one-way and moving platforms, crates, ice, conveyors, springs, water, wind, ladders; enemies that patrol, chase (also around walls), flee, hop, shoot, or follow a path, and that can be made to see only what is in front of them and not behind a wall; doors that lead to each other; signs and names on things.
- **Rules**: events, conditions, and actions, with `else` and `wait`; variables, random numbers, checkpoints, several levels, time limits.
- **Looks**: shapes or pixel sprites with animations, backgrounds with up to four moving layers, particles, floating texts, shaking, flashes, HUD with texts and bars (also for the health of a boss) that can depend on the level and on conditions, small health bars over damaged things. Pictures are written as text in the game file.
- **Sound**: 22 built-in effects and 5 pieces of music, all synthesized; a game can define its own notes and tunes.

Notes on the AI connection:

- The key is only sent over HTTPS, or to this computer. It is never printed, and redirects are not followed.
- A key only goes where it belongs. In `geai.config.json`, `api_key` needs `provider`; settings for one provider are ignored if another one is chosen on the command line; and an address (`base_url`) from the file is not combined with a key from the environment, because the file may have come with somebody else's project. To use such an address with that key, give it with `--base-url` or `GEAI_BASE_URL`.
- With Claude models that support it, the server-side `fallbacks` option is on: if the model declines a request, the API passes it to another Claude model.
- The default model `claude-opus-5-6` requires 30-day data retention. Organizations with zero data retention can use `--model claude-opus-5-5`.

## Architecture

| Library | Contents |
|---|---|
| `geai_core` | Portable. `types`, `memory` (arena, stack, pool, tracker), `ecs` (SoA in one `LinearArena`, `memcpy` snapshots), `physics` (deterministic 2D, spatial grid), `observer` (JSON scene graph, anomaly detector, CPU renderer), `ipc` (C ABI), `json` (strict parser, JSON Pointer, RFC 6902 patch), `audio` (synthesizer, sequencer, mixer), `game` (below) |
| `geai_platform` | Win32/GDI window, keyboard, mouse, gamepad (XInput), sound output (WASAPI), picture files, 60 Hz frame pacer |
| `geai_ai` | `llm` (WinHTTP, streaming, retries, cancel; Anthropic, OpenAI, Gemini, OpenAI-compatible), `director` (interview, build and repair loop, live changes with undo) |
| `geai_studio_lib` | play screen and commands of `geai_studio` |

The game layer:

- **`blueprint.hpp`** compiles a JSON document (`"format": "geai.blueprint/1"`) into engine data. It is strict: unknown members, wrong types, dangling names, and out-of-range numbers are errors with a JSON pointer, a code, and a hint, made to be fed back to a model.
- **`game.hpp`** runs it: controllers, enemy behaviors, triggers and rules, score, lives, levels. All state is plain memory, so snapshots, undo, and hot reload work at any tick.
- **`playtest.hpp`** checks a game without a window: does it survive without input, can the player move, does anything leave the world or get stuck, and can every level be finished? The last one is a search with snapshots; each solution found is replayed for verification.
- **`game_view.hpp`** draws the state into the CPU framebuffer.

Headless use stays independent of all that: `geai_cli` and the C ABI in `engine_api.h`, also as `geai.dll`, link only the core. The C ABI covers worlds (entities, raycasts, box queries, collisions, snapshots) and whole games (load, step, observe as JSON, render, snapshots, playtest), so that other programs and learning agents can use the engine; [examples/python](examples/python) does so with nothing but Python's standard library.

## Building (Windows / Visual Studio 2022)

### Option A: Ninja presets (`debug`, `release`, `release-avx2`)

```powershell
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release && cmake --build --preset release && ctest --preset release'
```

### Option B: Visual Studio multi-config preset

```powershell
$cmake = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
& "$cmake\cmake.exe" --preset vs2022
& "$cmake\cmake.exe" --build --preset vs2022-debug
& "$cmake\ctest.exe" --test-dir build\vs2022 -C Debug --output-on-failure
```

The programs are then in `build\vs2022\Debug`.

Options: `GEAI_ENABLE_AVX2`, `GEAI_ENABLE_ASAN`, `GEAI_BUILD_TESTS`, `GEAI_BUILD_CLI`, `GEAI_BUILD_STUDIO`, `GEAI_BUILD_SHARED`. The last four are off by default when the engine is added with `add_subdirectory()`.

## Headless CLI

```powershell
.\build\release\geai_cli.exe --steps 120 --ppm frame.ppm
```

`--repl` reads one command per line and answers each with one line of JSON; `help` lists the commands:

```text
spawn X Y VX VY HALF_W HALF_H [TAG] [STATIC]     destroy ID     get ID     position ID X Y     velocity ID VX VY
step [N] [DT]     save [SLOT]     restore [SLOT]     hash     observe     render [PATH]     quit
```

## Guarantees and Limits

- Strict warnings as errors (`/W4 /WX /permissive-`); deterministic floating point (`/fp:precise`).
- The same blueprint and input give the same state, bit for bit, in debug, release, and AVX2 builds. A test compares against a fixed hash.
- No heap allocation while ticking physics or a game; a test counts them. Loading, snapshots, hot reload, and the AI do allocate.
- Every test fails if the engine's memory tracker or the debug CRT reports a leak.
- 2D only. No network play and no import of sound files: games are one JSON file each, imported pictures included. The window, sound, picture import, and the AI client exist only on Windows; the core has code paths for GCC/Clang that have not been compiled regularly.
