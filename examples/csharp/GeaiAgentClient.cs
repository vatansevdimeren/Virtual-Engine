// Zero-dependency C# (.NET 8+) client for Virtual Engine v9.0.0 (`geai_agent`).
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
/// Zero-dependency subprocess wrapper for <c>geai_agent</c> CLI commands (Virtual Engine v9.0.0).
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
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            try
            {
                process.Kill(entireProcessTree: true);
            }
            catch
            {
                // Ignore race where process exited just before kill.
            }
            throw new TimeoutException($"geai_agent timed out after {(timeout ?? DefaultTimeout).TotalSeconds:0.#}s.");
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
        CancellationToken ct = default)
    {
        var args = new List<string> { "playtest-bot", dllPath, "--persona", persona };
        if (ticks.HasValue) { args.Add("--ticks"); args.Add(ticks.Value.ToString()); }
        if (seed.HasValue) { args.Add("--seed"); args.Add(seed.Value.ToString()); }
        if (visualAudit) { args.Add("--visual-audit"); }
        if (!string.IsNullOrEmpty(style)) { args.Add("--style"); args.Add(style); }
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

    private Process? _process;
    private int _nextId = 1;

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

        _process = Process.Start(psi)
            ?? throw new InvalidOperationException($"Failed to start {AgentPath} daemon");
    }

    public async Task<JsonDocument> SendAsync(
        IDictionary<string, object?> request,
        CancellationToken ct = default)
    {
        if (_process is null || _process.HasExited)
        {
            Start();
        }

        var payload = new Dictionary<string, object?>(request);
        if (!payload.ContainsKey("id") || payload["id"] is null)
        {
            payload["id"] = _nextId++;
        }

        string line = JsonSerializer.Serialize(payload);
        await _process!.StandardInput.WriteLineAsync(line.AsMemory(), ct).ConfigureAwait(false);
        await _process.StandardInput.FlushAsync(ct).ConfigureAwait(false);

        string? response = await _process.StandardOutput.ReadLineAsync(ct).ConfigureAwait(false);
        if (response is null)
        {
            throw new EndOfStreamException("geai_agent daemon closed stdout unexpectedly.");
        }

        return JsonDocument.Parse(response);
    }

    public Task<JsonDocument> PingAsync(CancellationToken ct = default) =>
        SendAsync(new Dictionary<string, object?> { ["cmd"] = "ping" }, ct);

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
        CancellationToken ct = default)
    {
        var req = new Dictionary<string, object?> { ["cmd"] = "session_step" };
        if (ticks.HasValue) req["ticks"] = ticks.Value;
        if (buttons.HasValue) req["buttons"] = buttons.Value;
        if (mouseButtons.HasValue) req["mouse_buttons"] = mouseButtons.Value;
        if (mouseX.HasValue) req["mouse_x"] = mouseX.Value;
        if (mouseY.HasValue) req["mouse_y"] = mouseY.Value;
        if (keys is not null) req["keys"] = keys;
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
        if (_process is null) return;
        Process proc = _process;
        _process = null;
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
        proc.Dispose();
    }

    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
