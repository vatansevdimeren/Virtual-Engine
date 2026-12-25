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
      "projectTarget": "geai_studio.exe",
      "name": "Play Altin Tepeler (Studio)",
      "args": [
        "play",
        "${workspaceRoot}\\games\\altin_tepeler.json"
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
- **F3**: Toggle Debug Hitbox Overlay
- **F12**: Save Lossless PNG Screenshot
- **M / + / -**: Mute & Volume Control
- **Esc**: Exit
