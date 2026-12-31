# Contributing to Virtual Engine (`GameEngineForAI`)

Welcome! Virtual Engine is a zero-dependency, bare-metal **C++20 / C11 / DirectX 11** deterministic game engine built for both **human engineers** and **15–40 parallel AI coding agents**.

---

## 1. Git Branching Workflow

`main` is always buildable and 100% green on CI (Debug, Release, and ASan). Never push large unreviewed refactors directly to `main`.

1. **Sync `main` first:**
   ```powershell
   git fetch --all --prune
   git pull --rebase origin main
   ```
2. **Create a focused topic branch** using one of these prefixes:
   - `feat/<topic>` — New engine features, ABI extensions, or showcase games (e.g. `feat/csm-shadows`).
   - `fix/<topic>` — Bug fixes or determinism/security patches (e.g. `fix/obb-sat-edge`).
   - `refactor/<topic>` — Clean Code, readability, naming, or SRP modularization (e.g. `refactor/clean-code-physics3d`).
   - `docs/<topic>` — Documentation, guides, or media updates.
3. **Keep branches small and disjoint:** Each branch should own a clear vertical slice so multiple contributors and AI agents never collide.
4. **Rebase before merging or pushing:**
   ```powershell
   git fetch --all --prune
   git pull --rebase origin main
   ```

---

## 2. Clean Code & C++20 Naming Standards

Code is read far more often than it is written. Write C++ that any human developer can understand in a single pass:

- **Compiler bar:** C++20 / C11, MSVC `/W4 /WX /permissive- /fp:precise`. **Zero warnings, zero memory leaks, zero third-party dependencies.**
- **Descriptive `snake_case` naming:** Avoid cryptic 1–2 letter local variables (`buf`, `cb`, `q`, `l`, `d`, `bb`, `rr`, `ra`, `rb`) outside trivial loop counters (`i`, `j`) or standard math coordinates (`x`, `y`, `z`, `u`, `v`). Prefer `frame_buffer`, `mesh_cb_data`, `quad`, `light`, `decal`, `billboard`, `rounded_rect`, `lever_arm_a`, `contact_normal`.
- **Single Responsibility Principle (SRP):** Extract cohesive helper functions (`extract_frustum_planes_lh`, `compute_doppler_pitch_multiplier`, `validate_mesh_buffers`) instead of writing 200-line monoliths.
- **Explain *why*, not *what*:** Add concise English comments for non-obvious invariants:
  - Coordinate systems (DirectX 11 Left-Handed Y-up, clockwise front-face winding; Physics SI meters/kg/seconds).
  - ABI contracts (`GEAI_MODULE_API_VERSION`, `GEAI_HOST_HAS`, append-only `GeaiHostContext`).
  - Math derivations (15-axis SAT, Gribb-Hartmann frustum extraction, Baumgarte joint stabilization, Schlick Fresnel).
- **Binary ABI compatibility:** Never reorder, remove, or change existing fields in `engine/include/geai/module_api.h`; always append new callbacks and bump `GEAI_MODULE_ABI_MINOR`.

---

## 3. Local Build & Verification Checklist

Before pushing or opening a PR, run all checks locally:

```powershell
# 1. Debug build & 117 Debug CTests (strict /W4 /WX + CRT leak check)
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure -j 4

# 2. Release build & 117 Release CTests (total 234 CTests)
cmake --preset release
cmake --build --preset release
ctest --preset release --output-on-failure -j 4

# 3. Multi-agent conflict check & headless DX11 visual QA
.\build\release\geai_agent.exe verify-conflicts games\neon_crypt\manifests --check-files --repo-root .
.\build\release\geai_agent.exe module-run build\release\apex_horizon.dll --ticks 120 --frames 4 --verify-determinism --verify-snapshot --out strip.png
.\build\release\geai_agent.exe audit-visual strip.png --frames 4
```

If you edit any `.hlsl` shader, also run:
```powershell
.\build\release\geai_agent.exe check-shader <path/to/shader.hlsl>
```
