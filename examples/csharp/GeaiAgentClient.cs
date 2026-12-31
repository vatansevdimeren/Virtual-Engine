// Zero-dependency C# (.NET 8+) client for Virtual Engine v10.5.0 / ABI v5.5 (`geai_agent`).
// Uses only System.Diagnostics.Process and System.Text.Json.

#nullable enable

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace GameEngineForAI;

/// <summary>Result returned from a one-shot <c>geai_agent</c> CLI invocation.</summary>
public sealed record GeaiCommandResult(
    int ExitCode,
    string StdOut,
    string StdErr,
    JsonDocument? Json) : IDisposable
{
    public bool Succeeded => ExitCode == 0;

    public void Dispose() => Json?.Dispose();
}

/// <summary>
/// Zero-dependency subprocess wrapper for <c>geai_agent</c> CLI commands (Virtual Engine v10.5.0 / ABI v5.5).
/// </summary>
public sealed class GeaiAgentClient
{
    public string AgentPath { get; }
    public string? WorkingDirectory { get; }
    public TimeSpan DefaultTimeout { get; }

    public GeaiAgentClient(
        string? agentPath = null,
        string? workingDirectory = null,
        TimeSpan? defaultTimeout = null)
    {
        AgentPath = agentPath ?? FindAgentExecutable();
        WorkingDirectory = workingDirectory;
        DefaultTimeout = defaultTimeout ?? TimeSpan.FromSeconds(60);
    }

    public static string FindAgentExecutable()
    {
        string? env = Environment.GetEnvironmentVariable("GEAI_AGENT");
        if (!string.IsNullOrWhiteSpace(env))
        {
            return Path.GetFullPath(env);
        }

        string exeName = OperatingSystem.IsWindows() ? "geai_agent.exe" : "geai_agent";
        string[] candidates =
        [
            Path.Combine(AppContext.BaseDirectory, exeName),
            Path.Combine(Directory.GetCurrentDirectory(), "build", "release", exeName),
            Path.Combine(Directory.GetCurrentDirectory(), "build", "debug", exeName),
        ];

        foreach (string candidate in candidates)
        {
            if (File.Exists(candidate))
            {
                return Path.GetFullPath(candidate);
            }
        }

        throw new FileNotFoundException(
            $"Could not locate {exeName}. Build the engine first or set GEAI_AGENT.");
    }

    public async Task<GeaiCommandResult> RunAsync(
        IReadOnlyList<string> args,
        TimeSpan? timeout = null,
        CancellationToken cancellationToken = default)
    {
        var psi = new ProcessStartInfo
        {
            FileName = AgentPath,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };

        if (!string.IsNullOrEmpty(WorkingDirectory))
        {
            psi.WorkingDirectory = WorkingDirectory;
        }

        foreach (string arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = Process.Start(psi)
            ?? throw new InvalidOperationException($"Failed to start {AgentPath}");

        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        cts.CancelAfter(timeout ?? DefaultTimeout);

        Task<string> stdoutTask = process.StandardOutput.ReadToEndAsync(cts.Token);
        Task<string> stderrTask = process.StandardError.ReadToEndAsync(cts.Token);

        try
        {
            await process.WaitForExitAsync(cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            try
            {
                process.Kill(entireProcessTree: true);
            }
            catch
            {
                // Ignore race where process exited just before kill.
            }
            if (!cancellationToken.IsCancellationRequested)
            {
                throw new TimeoutException($"geai_agent timed out after {(timeout ?? DefaultTimeout).TotalSeconds:0.#}s.");
            }
            throw;
        }

        string stdout = await stdoutTask.ConfigureAwait(false);
        string stderr = await stderrTask.ConfigureAwait(false);
        JsonDocument? json = TryParseJson(stdout);

        return new GeaiCommandResult(process.ExitCode, stdout, stderr, json);
    }

    public Task<GeaiCommandResult> CapabilitiesAsync(CancellationToken ct = default) =>
        RunAsync(["capabilities"], cancellationToken: ct);

    public Task<GeaiCommandResult> NewGameAsync(
        string gameDir,
        string name,
        string? template = null,
        string? style = null,
        bool is3d = false,
        CancellationToken ct = default)
    {
        var args = new List<string> { "new-game", gameDir, "--name", name };
        if (!string.IsNullOrEmpty(template)) { args.Add("--template"); args.Add(template); }
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
        if (is3d) { args.Add("--3d"); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> BuildGameAsync(
        string gameDir,
        string? config = null,
        string? engineInclude = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "build-game", gameDir };
        if (!string.IsNullOrEmpty(config)) { args.Add("--config"); args.Add(config); }
        if (!string.IsNullOrEmpty(engineInclude)) { args.Add("--engine-include"); args.Add(engineInclude); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> ModuleRunAsync(
        string dllPath,
        int? ticks = null,
        int? frames = null,
        int? width = null,
        int? height = null,
        bool debug = false,
        bool verifyDeterminism = false,
        bool verifySnapshot = false,
        string? style = null,
        string? shader = null,
        string? pak = null,
        int? fuzzTicks = null,
        uint? seed = null,
        string? recordInputs = null,
        string? replayInputs = null,
        string? exportWav = null,
        bool profile = false,
        string? trace = null,
        string? traceOut = null,
        bool som = false,
        string? somJson = null,
        bool multiCam = false,
        string? debugView = null,
        string? outPath = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "module-run", dllPath };
        if (ticks.HasValue) { args.Add("--ticks"); args.Add(ticks.Value.ToString()); }
        if (frames.HasValue) { args.Add("--frames"); args.Add(frames.Value.ToString()); }
        if (width.HasValue) { args.Add("--width"); args.Add(width.Value.ToString()); }
        if (height.HasValue) { args.Add("--height"); args.Add(height.Value.ToString()); }
        if (debug) { args.Add("--debug"); }
        if (verifyDeterminism) { args.Add("--verify-determinism"); }
        if (verifySnapshot) { args.Add("--verify-snapshot"); }
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
        if (!string.IsNullOrEmpty(shader)) { args.Add("--shader"); args.Add(shader); }
        if (!string.IsNullOrEmpty(pak)) { args.Add("--pak"); args.Add(pak); }
        if (fuzzTicks.HasValue) { args.Add("--fuzz-ticks"); args.Add(fuzzTicks.Value.ToString()); }
        if (seed.HasValue) { args.Add("--seed"); args.Add(seed.Value.ToString()); }
        if (!string.IsNullOrEmpty(recordInputs)) { args.Add("--record-inputs"); args.Add(recordInputs); }
        if (!string.IsNullOrEmpty(replayInputs)) { args.Add("--replay-inputs"); args.Add(replayInputs); }
        if (!string.IsNullOrEmpty(exportWav)) { args.Add("--export-wav"); args.Add(exportWav); }
        if (profile) { args.Add("--profile"); }
        if (!string.IsNullOrEmpty(trace)) { args.Add("--trace"); args.Add(trace); }
        if (!string.IsNullOrEmpty(traceOut)) { args.Add("--trace-out"); args.Add(traceOut); }
        if (som) { args.Add("--som"); }
        if (!string.IsNullOrEmpty(somJson)) { args.Add("--som-json"); args.Add(somJson); }
        if (multiCam) { args.Add("--multi-cam"); }
        if (!string.IsNullOrEmpty(debugView)) { args.Add("--debug-view"); args.Add(debugView); }
        if (!string.IsNullOrEmpty(outPath)) { args.Add("--out"); args.Add(outPath); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> PlaytestBotAsync(
        string dllPath,
        string persona = "explorer",
        int? ticks = null,
        ulong? seed = null,
        bool visualAudit = false,
        string? style = null,
        string? outHeatmap = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "playtest-bot", dllPath, "--persona", persona };
        if (ticks.HasValue) { args.Add("--ticks"); args.Add(ticks.Value.ToString()); }
        if (seed.HasValue) { args.Add("--seed"); args.Add(seed.Value.ToString()); }
        if (visualAudit) { args.Add("--visual-audit"); }
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
        if (!string.IsNullOrEmpty(outHeatmap)) { args.Add("--out"); args.Add(outHeatmap); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> StyleInitAsync(
        string outPath,
        string preset = "tactical_clean",
        CancellationToken ct = default) =>
        RunAsync(["style-init", outPath, "--preset", preset], cancellationToken: ct);

    public Task<GeaiCommandResult> ScaffoldAsync(
        string gameDir,
        string systemName,
        string phase,
        string owner,
        bool is3d = false,
        bool withShader = false,
        CancellationToken ct = default)
    {
        var args = new List<string> { "scaffold", gameDir, systemName, "--phase", phase, "--owner", owner };
        if (is3d) { args.Add("--3d"); }
        if (withShader) { args.Add("--with-shader"); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> QaGateAsync(
        string dllPath,
        string manifestsDir,
        string scenarioPath,
        string? style = null,
        string? outPath = null,
        string? repoRoot = null,
        CancellationToken ct = default)
    {
        var args = new List<string>
        {
            "qa-gate", dllPath,
            "--manifests", manifestsDir,
            "--scenario", scenarioPath,
        };
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
        if (!string.IsNullOrEmpty(outPath)) { args.Add("--out"); args.Add(outPath); }
        if (!string.IsNullOrEmpty(repoRoot)) { args.Add("--repo-root"); args.Add(repoRoot); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> VerifyConflictsAsync(
        string manifestDir,
        bool checkFiles = false,
        string? repoRoot = null,
        bool mermaid = false,
        CancellationToken ct = default)
    {
        var args = new List<string> { "verify-conflicts", manifestDir };
        if (checkFiles) { args.Add("--check-files"); }
        if (!string.IsNullOrEmpty(repoRoot)) { args.Add("--repo-root"); args.Add(repoRoot); }
        if (mermaid) { args.Add("--mermaid"); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> AuditVisualAsync(
        string imagePath,
        int? frames = null,
        string? style = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "audit-visual", imagePath };
        if (frames.HasValue) { args.Add("--frames"); args.Add(frames.Value.ToString()); }
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> DiffPngAsync(
        string aPath,
        string bPath,
        string? outPath = null,
        double? threshold = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "diff-png", aPath, bPath };
        if (!string.IsNullOrEmpty(outPath)) { args.Add("--out"); args.Add(outPath); }
        if (threshold.HasValue) { args.Add("--threshold"); args.Add(threshold.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> BenchmarkAsync(
        string dllPath,
        int? ticks = null,
        string? traceOut = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "benchmark", dllPath };
        if (ticks.HasValue) { args.Add("--ticks"); args.Add(ticks.Value.ToString()); }
        if (!string.IsNullOrEmpty(traceOut)) { args.Add("--trace-out"); args.Add(traceOut); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> BenchmarkAsync(
        IReadOnlyList<string> dllPaths,
        int? ticks = null,
        string? traceOut = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "benchmark" };
        args.AddRange(dllPaths);
        if (ticks.HasValue) { args.Add("--ticks"); args.Add(ticks.Value.ToString()); }
        if (!string.IsNullOrEmpty(traceOut)) { args.Add("--trace-out"); args.Add(traceOut); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> ContextDumpAsync(
        string dllPath,
        int? ticks = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "context-dump", dllPath };
        if (ticks.HasValue) { args.Add("--ticks"); args.Add(ticks.Value.ToString()); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> InspectDllAsync(
        string dllPath,
        CancellationToken ct = default) =>
        RunAsync(["inspect-dll", dllPath], cancellationToken: ct);

    public Task<GeaiCommandResult> AssetGenAsync(
        string outPath,
        string kind = "hd_hero",
        string? vectorJson = null,
        int? size = null,
        string? style = null,
        ulong? seed = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "asset-gen", outPath, "--kind", kind };
        if (!string.IsNullOrEmpty(vectorJson)) { args.Add("--vector-json"); args.Add(vectorJson); }
        if (size.HasValue) { args.Add("--size"); args.Add(size.Value.ToString()); }
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
        if (seed.HasValue) { args.Add("--seed"); args.Add(seed.Value.ToString()); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> AssetGen3dAsync(
        string outPath,
        string kind = "crate",
        string? color = null,
        double? scale = null,
        double? metallic = null,
        double? roughness = null,
        string? meshJson = null,
        string? previewOut = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "asset-gen-3d", outPath, "--kind", kind };
        if (!string.IsNullOrEmpty(color)) { args.Add("--color"); args.Add(color); }
        if (scale.HasValue) { args.Add("--scale"); args.Add(scale.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        if (metallic.HasValue) { args.Add("--metallic"); args.Add(metallic.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        if (roughness.HasValue) { args.Add("--roughness"); args.Add(roughness.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        if (!string.IsNullOrEmpty(meshJson)) { args.Add("--mesh-json"); args.Add(meshJson); }
        if (!string.IsNullOrEmpty(previewOut)) { args.Add("--preview-out"); args.Add(previewOut); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> SfxGenAsync(
        string outPath,
        string kind = "laser",
        double? duration = null,
        ulong? seed = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "sfx-gen", outPath, "--kind", kind };
        if (duration.HasValue) { args.Add("--duration"); args.Add(duration.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)); }
        if (seed.HasValue) { args.Add("--seed"); args.Add(seed.Value.ToString()); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> AssetCookAsync(
        string inPath,
        string outPath,
        int? tolerance = null,
        bool noRemoveBg = false,
        bool noCrop = false,
        int? width = null,
        int? height = null,
        bool pixelArt = false,
        CancellationToken ct = default)
    {
        var args = new List<string> { "asset-cook", inPath, outPath };
        if (tolerance.HasValue) { args.Add("--tolerance"); args.Add(tolerance.Value.ToString()); }
        if (noRemoveBg) { args.Add("--no-remove-bg"); }
        if (noCrop) { args.Add("--no-crop"); }
        if (width.HasValue) { args.Add("--width"); args.Add(width.Value.ToString()); }
        if (height.HasValue) { args.Add("--height"); args.Add(height.Value.ToString()); }
        if (pixelArt) { args.Add("--pixel-art"); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> AssetCook3dAsync(
        string inGlbPath,
        string outDir,
        CancellationToken ct = default) =>
        RunAsync(["asset-cook-3d", inGlbPath, "--out", outDir], cancellationToken: ct);

    public Task<GeaiCommandResult> AssetVerifyAsync(
        string manifestPath,
        string? repoRoot = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "asset-verify", manifestPath };
        if (!string.IsNullOrEmpty(repoRoot)) { args.Add("--repo-root"); args.Add(repoRoot); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> PackageAsync(
        string dllPath,
        string outDir,
        string? assetsDir = null,
        string? name = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "package", dllPath, "--out", outDir };
        if (!string.IsNullOrEmpty(assetsDir)) { args.Add("--assets"); args.Add(assetsDir); }
        if (!string.IsNullOrEmpty(name)) { args.Add("--name"); args.Add(name); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> CheckShaderAsync(
        string hlslPath,
        string? entry = null,
        string? profile = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "check-shader", hlslPath };
        if (!string.IsNullOrEmpty(entry)) { args.Add("--entry"); args.Add(entry); }
        if (!string.IsNullOrEmpty(profile)) { args.Add("--profile"); args.Add(profile); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> TestScenarioAsync(
        string dllPath,
        string scenarioPath,
        CancellationToken ct = default) =>
        RunAsync(["test-scenario", dllPath, scenarioPath], cancellationToken: ct);

    public Task<GeaiCommandResult> SceneValidateAsync(
        string scenePath,
        CancellationToken ct = default) =>
        RunAsync(["scene-validate", scenePath], cancellationToken: ct);

    public Task<GeaiCommandResult> ScenePatchAsync(
        string scenePath,
        string patchPath,
        string? outPath = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "scene-patch", scenePath, patchPath };
        if (!string.IsNullOrEmpty(outPath)) { args.Add("--out"); args.Add(outPath); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> InputValidateAsync(
        string inputMapPath,
        CancellationToken ct = default) =>
        RunAsync(["input-validate", inputMapPath], cancellationToken: ct);

    public Task<GeaiCommandResult> LevelValidateAsync(
        string levelPath,
        CancellationToken ct = default) =>
        RunAsync(["level-validate", levelPath], cancellationToken: ct);

    public Task<GeaiCommandResult> Level3dValidateAsync(
        string level3dPath,
        CancellationToken ct = default) =>
        RunAsync(["level3d-validate", level3dPath], cancellationToken: ct);

    public Task<GeaiCommandResult> Level3dPreviewAsync(
        string level3dPath,
        string outPath,
        bool multiCam = false,
        bool som = false,
        int? width = null,
        int? height = null,
        bool auditVisual = false,
        CancellationToken ct = default)
    {
        var args = new List<string> { "level3d-preview", level3dPath, "--out", outPath };
        if (multiCam) { args.Add("--multi-cam"); }
        if (som) { args.Add("--som"); }
        if (width.HasValue) { args.Add("--width"); args.Add(width.Value.ToString()); }
        if (height.HasValue) { args.Add("--height"); args.Add(height.Value.ToString()); }
        if (auditVisual) { args.Add("--audit-visual"); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> Level3dPatchAsync(
        string level3dPath,
        string patchPath,
        string? outPath = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "level3d-patch", level3dPath, patchPath };
        if (!string.IsNullOrEmpty(outPath)) { args.Add("--out"); args.Add(outPath); }
        return RunAsync(args, cancellationToken: ct);
    }

    public Task<GeaiCommandResult> Render3dDemoAsync(
        string? outPath = null,
        int? width = null,
        int? height = null,
        string? objPath = null,
        CancellationToken ct = default)
    {
        var args = new List<string> { "render-3d-demo" };
        if (!string.IsNullOrEmpty(outPath)) { args.Add("--out"); args.Add(outPath); }
        if (width.HasValue) { args.Add("--width"); args.Add(width.Value.ToString()); }
        if (height.HasValue) { args.Add("--height"); args.Add(height.Value.ToString()); }
        if (!string.IsNullOrEmpty(objPath)) { args.Add("--obj"); args.Add(objPath); }
        return RunAsync(args, cancellationToken: ct);
    }

    private static JsonDocument? TryParseJson(string text)
    {
        string trimmed = text.Trim();
        if (trimmed.Length == 0 || (trimmed[0] != '{' && trimmed[0] != '['))
        {
            return null;
        }
        try
        {
            return JsonDocument.Parse(trimmed);
        }
        catch (JsonException)
        {
            return null;
        }
    }
}

/// <summary>
/// Persistent newline-delimited JSON-RPC client for <c>geai_agent daemon</c>.
/// Supports zero-cold-start stateful gameplay sessions (<c>session_*</c>).
/// </summary>
public sealed class GeaiDaemonClient : IAsyncDisposable, IDisposable
{
    public string AgentPath { get; }
    public string? WorkingDirectory { get; }

    private const int MaxStderrLines = 256;

    private Process? _process;
    private readonly SemaphoreSlim _sendLock = new(1, 1);
    private readonly object _stderrLock = new();
    private readonly Queue<string> _stderrLines = new();
    private int _nextId = 1;

    /// <summary>Rolling tail of stderr emitted by the daemon process.</summary>
    public string StdErr
    {
        get
        {
            lock (_stderrLock)
            {
                return string.Join(Environment.NewLine, _stderrLines);
            }
        }
    }

    public GeaiDaemonClient(string? agentPath = null, string? workingDirectory = null)
    {
        AgentPath = agentPath ?? GeaiAgentClient.FindAgentExecutable();
        WorkingDirectory = workingDirectory;
    }

    public void Start()
    {
        if (_process is { HasExited: false })
        {
            return;
        }

        Process? stale = Interlocked.Exchange(ref _process, null);
        if (stale is not null)
        {
            try
            {
                stale.CancelErrorRead();
            }
            catch
            {
                // Ignore if async error read was never started or already ended.
            }
            stale.Dispose();
        }

        lock (_stderrLock)
        {
            _stderrLines.Clear();
        }

        var psi = new ProcessStartInfo
        {
            FileName = AgentPath,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
            StandardInputEncoding = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false),
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.ArgumentList.Add("daemon");

        if (!string.IsNullOrEmpty(WorkingDirectory))
        {
            psi.WorkingDirectory = WorkingDirectory;
        }

        var proc = Process.Start(psi)
            ?? throw new InvalidOperationException($"Failed to start {AgentPath} daemon");

        // Drain stderr asynchronously so >4KB output cannot deadlock the child process.
        proc.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is null) return;
            lock (_stderrLock)
            {
                if (_stderrLines.Count >= MaxStderrLines)
                {
                    _stderrLines.Dequeue();
                }
                _stderrLines.Enqueue(e.Data);
            }
        };
        proc.BeginErrorReadLine();

        _process = proc;
    }

    public async Task<JsonDocument> SendAsync(
        IDictionary<string, object?> request,
        CancellationToken ct = default)
    {
        await _sendLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            if (_process is null || _process.HasExited)
            {
                Start();
            }

            Process proc = _process!;
            var payload = new Dictionary<string, object?>(request);
            if (!payload.ContainsKey("id") || payload["id"] is null)
            {
                payload["id"] = _nextId++;
            }

            string line = JsonSerializer.Serialize(payload);
            await proc.StandardInput.WriteLineAsync(line.AsMemory(), ct).ConfigureAwait(false);
            await proc.StandardInput.FlushAsync(ct).ConfigureAwait(false);

            string? response = await proc.StandardOutput.ReadLineAsync(ct).ConfigureAwait(false);
            if (response is null)
            {
                throw new EndOfStreamException("geai_agent daemon closed stdout unexpectedly.");
            }

            return JsonDocument.Parse(response);
        }
        finally
        {
            _sendLock.Release();
        }
    }

    public Task<JsonDocument> PingAsync(CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?> { ["cmd"] = "ping" }, ct);

    public Task<JsonDocument> ExecAsync(
        string subcommand,
        IReadOnlyList<string>? args = null,
        CancellationToken ct = default)
    {
        var cmdArgs = new List<string> { subcommand };
        if (args is not null)
        {
            cmdArgs.AddRange(args);
        }
        return SendAsync(new Dictionary<string, object?>
        {
            ["cmd"] = "exec",
            ["args"] = cmdArgs,
        }, ct);
    }

    public Task<JsonDocument> ExecAsync(
        IReadOnlyList<string> args,
        CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?>
        {
            ["cmd"] = "exec",
            ["args"] = args,
        }, ct);

    public Task<JsonDocument> CapabilitiesAsync(CancellationToken ct = default) =>
        ExecAsync("capabilities", ct: ct);

    public Task<JsonDocument> SessionOpenAsync(
        string dllPath,
        int? width = null,
        int? height = null,
        string? pak = null,
        string? style = null,
        string? shader = null,
        CancellationToken ct = default)
    {
        var req = new Dictionary<string, object?>
        {
            ["cmd"] = "session_open",
            ["dll"] = dllPath,
        };
        if (width.HasValue) req["width"] = width.Value;
        if (height.HasValue) req["height"] = height.Value;
        if (!string.IsNullOrEmpty(pak)) req["pak"] = pak;
        if (!string.IsNullOrEmpty(style)) req["style"] = style;
        if (!string.IsNullOrEmpty(shader)) req["shader"] = shader;
        return SendAsync(req, ct);
    }

    public Task<JsonDocument> SessionStepAsync(
        int? ticks = null,
        uint? buttons = null,
        uint? mouseButtons = null,
        float? mouseX = null,
        float? mouseY = null,
        IReadOnlyList<int>? keys = null,
        float? mouseDx = null,
        float? mouseDy = null,
        uint? gamepadButtons = null,
        float? gamepadLx = null,
        float? gamepadLy = null,
        float? gamepadRx = null,
        float? gamepadRy = null,
        float? gamepadLt = null,
        float? gamepadRt = null,
        string? text = null,
        CancellationToken ct = default)
    {
        var req = new Dictionary<string, object?> { ["cmd"] = "session_step" };
        if (ticks.HasValue) req["ticks"] = ticks.Value;
        if (buttons.HasValue) req["buttons"] = buttons.Value;
        if (mouseButtons.HasValue) req["mouse_buttons"] = mouseButtons.Value;
        if (mouseX.HasValue) req["mouse_x"] = mouseX.Value;
        if (mouseY.HasValue) req["mouse_y"] = mouseY.Value;
        if (keys is not null) req["keys"] = keys;
        if (mouseDx.HasValue) req["mouse_dx"] = mouseDx.Value;
        if (mouseDy.HasValue) req["mouse_dy"] = mouseDy.Value;
        if (gamepadButtons.HasValue) req["gamepad_buttons"] = gamepadButtons.Value;
        if (gamepadLx.HasValue) req["gamepad_lx"] = gamepadLx.Value;
        if (gamepadLy.HasValue) req["gamepad_ly"] = gamepadLy.Value;
        if (gamepadRx.HasValue) req["gamepad_rx"] = gamepadRx.Value;
        if (gamepadRy.HasValue) req["gamepad_ry"] = gamepadRy.Value;
        if (gamepadLt.HasValue) req["gamepad_lt"] = gamepadLt.Value;
        if (gamepadRt.HasValue) req["gamepad_rt"] = gamepadRt.Value;
        if (!string.IsNullOrEmpty(text)) req["text"] = text;
        return SendAsync(req, ct);
    }

    public Task<JsonDocument> SessionInspectAsync(CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?> { ["cmd"] = "session_inspect" }, ct);

    public Task<JsonDocument> SessionScreenshotAsync(
        string outPath,
        bool som = false,
        bool debug = false,
        bool multiCam = false,
        string? debugView = null,
        CancellationToken ct = default)
    {
        var req = new Dictionary<string, object?>
        {
            ["cmd"] = "session_screenshot",
            ["out"] = outPath,
        };
        if (som) req["som"] = true;
        if (debug) req["debug"] = true;
        if (multiCam) req["multi_cam"] = true;
        if (!string.IsNullOrEmpty(debugView)) req["debug_view"] = debugView;
        return SendAsync(req, ct);
    }

    public Task<JsonDocument> SessionSnapshotSaveAsync(CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?> { ["cmd"] = "session_snapshot_save" }, ct);

    public Task<JsonDocument> SessionSnapshotRestoreAsync(CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?> { ["cmd"] = "session_snapshot_restore" }, ct);

    public Task<JsonDocument> SessionCloseAsync(CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?> { ["cmd"] = "session_close" }, ct);

    public async Task<JsonDocument> QuitAsync(CancellationToken ct = default)
    {
        try
        {
            return await SendAsync(new Dictionary<string, object?> { ["cmd"] = "quit" }, ct)
                .ConfigureAwait(false);
        }
        finally
        {
            await DisposeAsync().ConfigureAwait(false);
        }
    }

    public void Dispose()
    {
        Process? proc = Interlocked.Exchange(ref _process, null);
        if (proc is null) return;
        try
        {
            proc.StandardInput.Close();
        }
        catch
        {
            // Ignore closed pipe errors during shutdown.
        }
        try
        {
            if (!proc.WaitForExit(2000))
            {
                proc.Kill(entireProcessTree: true);
                proc.WaitForExit(2000);
            }
        }
        catch
        {
            // Ignore race on exit.
        }
        try
        {
            proc.CancelErrorRead();
        }
        catch
        {
            // Ignore if async error read was never started or already ended.
        }
        proc.Dispose();
    }

    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
