# Contributing to GameEngineForAI

Contributions from both **human engineers** and **AI coding agents** (Claude Code, Gemini CLI, Antigravity, Cursor, Codex) are welcome.

## Strict Engineering Standards

Every change must uphold the core engine contract:

- **Language & Flags:** C++20 and C11, compiled with MSVC `/W4 /WX /permissive- /fp:precise` (or `-Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off`).
- **Zero Warnings:** Warnings are treated as errors across all presets (`debug`, `release`, `release-avx2`).
- **Zero Memory Leaks:** Every CTest target runs with MSVC Debug CRT leak detection (`_CRTDBG_LEAK_CHECK_DF`) and `MemoryTracker` checks.
- **Zero Third-Party Dependencies:** Use only the C++20/C11 standard library and OS SDK APIs.
- **Bit-Exact Determinism:** Simulation, physics, audio synthesis, and gameplay DLLs must produce identical state hashes across repeated runs, snapshot/restore, and build presets.

## Local Verification Gate (Required Before Any PR)

```powershell
# 1. Configure & build Release and Debug
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset debug && cmake --build --preset debug && ctest --preset debug --output-on-failure'
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release && cmake --build --preset release && ctest --preset release --output-on-failure'

# 2. Verify multi-agent manifests and shaders
.\build\release\geai_agent.exe verify-conflicts games\neon_crypt\manifests --check-files --repo-root .
.\build\release\geai_agent.exe verify-conflicts games\cyber_arena\manifests --check-files --repo-root .
.\build\release\geai_agent.exe check-shader games\neon_crypt\shaders\neon_crypt.hlsl
```

## AI Agent Workflow

If you are working with an AI coding agent or multi-agent swarm, read [AGENTS.md](AGENTS.md) first for file-ownership partitioning, manifest rules, and visual QA verification.
