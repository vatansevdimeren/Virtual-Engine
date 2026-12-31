# GameEngineForAI C# SDK (`GeaiAgentClient`)

Zero-dependency .NET 8+ client library for `geai_agent` (Virtual Engine **v11.0.0** / gameplay module **ABI v5.6**, 32 `geai_agent` commands, CLI & persistent JSON-RPC daemon). Uses only `System.Diagnostics.Process` and `System.Text.Json`.

## Build

```powershell
dotnet build examples/csharp/GeaiAgentClient.csproj
```

## Quickstart — CLI Wrapper

```csharp
using GameEngineForAI;

var client = new GeaiAgentClient(); // auto-discovers geai_agent.exe or uses GEAI_AGENT env var

using var caps = await client.CapabilitiesAsync();
Console.WriteLine(caps.StdOut);

using var qa = await client.QaGateAsync(
    "build/debug/neon_crypt.dll",
    "games/neon_crypt/manifests",
    "games/neon_crypt/smoke.scenario.json",
    style: "tactical_clean");
Console.WriteLine($"QA exit code: {qa.ExitCode}");
```

## Quickstart — Persistent JSON-RPC Daemon

```csharp
using GameEngineForAI;

await using var daemon = new GeaiDaemonClient();
using var pong = await daemon.PingAsync();
using var opened = await daemon.SessionOpenAsync("build/debug/neon_crypt.dll", width: 640, height: 360);
using var saved = await daemon.SessionSnapshotSaveAsync();
using var stepped = await daemon.SessionStepAsync(ticks: 30, buttons: 2);
using var shot = await daemon.SessionScreenshotAsync("frame.png", som: true, debug: true);
using var restored = await daemon.SessionSnapshotRestoreAsync();
using var closed = await daemon.SessionCloseAsync();
using var quit = await daemon.QuitAsync();
```
