# Visual Studio 2022 Setup & F5 Launch Guide

## 1. Open Project in Visual Studio 2022
1. Launch **Visual Studio 2022** (with the *Desktop development with C++* workload).
2. Click **Open a local folder** and select `GameEngineForAI`.
3. Visual Studio automatically detects `CMakePresets.json`. Choose configure preset **`vs2022`** and build preset **`vs2022-release`** (or **`vs2022-debug`**).
4. Run **Build -> Build All** (`Ctrl+Shift+B`).

## 2. One-Click F5 Play (`launch.vs.json`)
Select **Debug -> Debug and Launch Settings** for `geai_agent.exe` (or `geai_studio.exe`) and paste these configurations into `.vs/launch.vs.json`:

```json
{
  "version": "0.2.1",
  "defaults": {},
  "configurations": [
    {
      "type": "default",
      "project": "CMakeLists.txt",
      "projectTarget": "geai_agent.exe",
      "name": "Play Neon Crypt 2.5D (DX11 HDR + Audio)",
      "args": [
        "module-run",
        "neon_crypt.dll",
        "--shader",
        "${workspaceRoot}\\games\\neon_crypt\\shaders\\neon_crypt.hlsl",
        "--window"
      ]
    },
    {
      "type": "default",
      "project": "CMakeLists.txt",
      "projectTarget": "geai_agent.exe",
      "name": "Play Cyber Arena 3D (DX11 3D + Audio)",
      "args": [
        "module-run",
        "cyber_arena.dll",
        "--window"
      ]
    },
    {
      "type": "default",
      "project": "CMakeLists.txt",
      "projectTarget": "geai_agent.exe",
      "name": "Play Apex Horizon 3D (DX11 PBR v2 + Audio)",
      "args": [
        "module-run",
        "apex_horizon.dll",
        "--window"
      ]
    },
    {
      "type": "default",
      "project": "CMakeLists.txt",
      "projectTarget": "geai_studio.exe",
      "name": "Play Golden Hills (Studio)",
      "args": [
        "play",
        "${workspaceRoot}\\games\\golden_hills.json"
      ]
    }
  ]
}
```

## 3. Controls in `--window` Mode
- **WASD / Arrow Keys**: Move
- **Mouse + Left Click / Space**: Aim & Fire
- **Right Click / Shift**: Dash
- **F1**: Live Telemetry Overlay (FPS, CPU/GPU ms, draws, lights, hot-reload count)
- **F2**: Live Interactive Entity Inspector / Engine Context Window
- **F3**: Toggle Debug Hitbox Overlay
- **F12**: Save Lossless PNG Screenshot
- **M / + / -**: Mute & Volume Control
- **Esc**: Exit

## 4. Portable Release Packaging
Build the Release preset with the shared C ABI (`geai.dll`) enabled, then bundle everything into `dist\GameEngineForAI-win64.zip`:

```powershell
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake --preset release -DGEAI_BUILD_SHARED=ON && cmake --build --preset release'
.\tools\package_release.ps1 -BuildDir build\release -OutZip dist\GameEngineForAI-win64.zip
```

The archive contains the statically linked executables (`geai_agent.exe`, `geai_studio.exe`, `geai_cli.exe`), `geai.dll` + `geai.lib`, all three showcase DLLs and their sources, `engine/include/geai/`, blueprint games, SDKs, `tools/install.ps1`, and documentation.
