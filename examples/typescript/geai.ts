/**
 * Zero-dependency TypeScript client and FFI declarations for GameEngineForAI.
 *
 * Supports Node.js 18+ and Bun 1.0+:
 *   - `GeaiClient` drives `geai_cli.exe --repl` (persistent stdin/stdout JSON-lines)
 *     and `geai_agent.exe` (`verify-conflicts`, `module-run`, `render-3d-demo`, `check-shader`).
 *   - `parseGeaiJson` preserves 64-bit entity IDs and ticks as `bigint`.
 *   - `GEAI_FFI_SYMBOLS` declares the full C ABI of `geai.dll` for `bun:ffi` or Node FFI loaders.
 */

import { execFile, spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface, type Interface as ReadlineInterface } from "node:readline";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

// ============================================================================
// Constants & Enums (matching engine/include/geai/engine_api.h)
// ============================================================================

export const GeaiResult = {
  OK: 0,
  ERR_INVALID_ARG: -1,
  ERR_OUT_OF_MEMORY: -2,
  ERR_BUFFER_TOO_SMALL: -3,
  ERR_INVALID_SLOT: -4,
  ERR_IO_FAILED: -5,
  ERR_CAPACITY: -6,
  ERR_NOT_FOUND: -7,
  ERR_INVALID_BLUEPRINT: -8,
} as const;

export type GeaiResultCode = (typeof GeaiResult)[keyof typeof GeaiResult];

export const GeaiEntityTag = {
  NONE: 0,
  PLAYER: 1,
  ENEMY: 2,
  WALL: 3,
  PROJECTILE: 4,
  HAZARD: 5,
  GOAL: 6,
} as const;

export type GeaiEntityTagValue = (typeof GeaiEntityTag)[keyof typeof GeaiEntityTag];

export const GeaiEntityFlag = {
  STATIC: 1,
  ACTIVE: 2,
} as const;

export const GeaiGameStatus = {
  PLAYING: 0,
  WON: 1,
  LOST: 2,
} as const;

export const GeaiButton = {
  LEFT: 1,
  RIGHT: 2,
  UP: 4,
  DOWN: 8,
  JUMP: 16,
  FIRE: 32,
  ACTION: 64,
  MOUSE: 128,
} as const;

export function secondPlayerButtons(buttons: number): number {
  return (buttons & 0xff) << 16;
}

export const GEAI_ALL_TAGS = 0xffffffff;
export const GEAI_MAX_SNAPSHOT_SLOTS = 16;

// ============================================================================
// BigInt-safe JSON Parsing (64-bit EntityId & Tick safe)
// ============================================================================

const BIGINT_KEYS = new Set(["id", "entity_id", "entity_a", "entity_b", "player_id", "tick"]);
const MAX_JSON_DEPTH = 512;
const INTEGER_TOKEN_RE = /^-?(?:0|[1-9]\d*)$/;

/**
 * Parses JSON produced by `geai_cli`, `geai_observe_json`, or `geai_game_observe_json`
 * without truncating 64-bit unsigned integer IDs (which exceed JS `Number.MAX_SAFE_INTEGER`).
 *
 * Uses a zero-dependency RFC 8259 character scanner so string literals containing
 * JSON-like text (e.g. `"id": 42` or sentinel strings) are never modified or corrupted.
 * Bare integer literals for direct keys in `BIGINT_KEYS` are converted to `bigint`.
 */
export function parseGeaiJson<T = unknown>(raw: string): T {
  const len = raw.length;
  let pos = 0;

  function skipWs(): void {
    while (pos < len) {
      const ch = raw.charCodeAt(pos);
      if (ch === 0x20 || ch === 0x09 || ch === 0x0a || ch === 0x0d) {
        pos++;
      } else {
        break;
      }
    }
  }

  function parseString(): string {
    const start = pos;
    pos++; // skip opening '"'
    while (pos < len) {
      const ch = raw.charCodeAt(pos);
      if (ch === 0x22) {
        pos++; // include closing '"'
        return JSON.parse(raw.slice(start, pos)) as string;
      }
      if (ch === 0x5c) {
        pos += 2; // skip escaped character
        continue;
      }
      if (ch < 0x20) {
        throw new SyntaxError(`Unescaped control character in JSON string at position ${pos}`);
      }
      pos++;
    }
    throw new SyntaxError("Unterminated JSON string");
  }

  function parseNumber(asBigInt: boolean): number | bigint {
    const start = pos;
    if (pos < len && raw.charCodeAt(pos) === 0x2d) {
      pos++;
    }
    while (pos < len) {
      const ch = raw.charCodeAt(pos);
      if (
        (ch >= 0x30 && ch <= 0x39) ||
        ch === 0x2e ||
        ch === 0x65 ||
        ch === 0x45 ||
        ch === 0x2b ||
        ch === 0x2d
      ) {
        pos++;
      } else {
        break;
      }
    }
    const token = raw.slice(start, pos);
    if (asBigInt && INTEGER_TOKEN_RE.test(token)) {
      return BigInt(token);
    }
    return JSON.parse(token) as number;
  }

  function parseObject(depth: number): Record<string, unknown> {
    if (depth > MAX_JSON_DEPTH) {
      throw new SyntaxError("JSON nesting depth exceeded");
    }
    pos++; // skip '{'
    skipWs();
    const obj: Record<string, unknown> = {};
    if (pos < len && raw.charCodeAt(pos) === 0x7d) {
      pos++;
      return obj;
    }
    while (true) {
      skipWs();
      if (pos >= len || raw.charCodeAt(pos) !== 0x22) {
        throw new SyntaxError(`Expected string key in JSON object at position ${pos}`);
      }
      const key = parseString();
      skipWs();
      if (pos >= len || raw.charCodeAt(pos) !== 0x3a) {
        throw new SyntaxError(`Expected ':' after object key at position ${pos}`);
      }
      pos++; // skip ':'
      const val = parseValue(depth + 1, BIGINT_KEYS.has(key));
      if (key === "__proto__") {
        Object.defineProperty(obj, key, {
          value: val,
          enumerable: true,
          writable: true,
          configurable: true,
        });
      } else {
        obj[key] = val;
      }
      skipWs();
      if (pos < len && raw.charCodeAt(pos) === 0x2c) {
        pos++;
        continue;
      }
      if (pos < len && raw.charCodeAt(pos) === 0x7d) {
        pos++;
        return obj;
      }
      throw new SyntaxError(`Expected ',' or '}' in JSON object at position ${pos}`);
    }
  }

  function parseArray(depth: number): unknown[] {
    if (depth > MAX_JSON_DEPTH) {
      throw new SyntaxError("JSON nesting depth exceeded");
    }
    pos++; // skip '['
    skipWs();
    const arr: unknown[] = [];
    if (pos < len && raw.charCodeAt(pos) === 0x5d) {
      pos++;
      return arr;
    }
    while (true) {
      arr.push(parseValue(depth + 1, false));
      skipWs();
      if (pos < len && raw.charCodeAt(pos) === 0x2c) {
        pos++;
        continue;
      }
      if (pos < len && raw.charCodeAt(pos) === 0x5d) {
        pos++;
        return arr;
      }
      throw new SyntaxError(`Expected ',' or ']' in JSON array at position ${pos}`);
    }
  }

  function parseValue(depth: number, asBigInt: boolean): unknown {
    skipWs();
    if (pos >= len) {
      throw new SyntaxError("Unexpected end of JSON input");
    }
    const ch = raw.charCodeAt(pos);
    if (ch === 0x7b) return parseObject(depth);
    if (ch === 0x5b) return parseArray(depth);
    if (ch === 0x22) return parseString();
    if (ch === 0x2d || (ch >= 0x30 && ch <= 0x39)) return parseNumber(asBigInt);
    if (raw.startsWith("true", pos)) {
      pos += 4;
      return true;
    }
    if (raw.startsWith("false", pos)) {
      pos += 5;
      return false;
    }
    if (raw.startsWith("null", pos)) {
      pos += 4;
      return null;
    }
    throw new SyntaxError(`Unexpected token '${raw[pos]}' in JSON at position ${pos}`);
  }

  const result = parseValue(0, false);
  skipWs();
  if (pos !== len) {
    throw new SyntaxError(`Unexpected trailing character in JSON at position ${pos}`);
  }
  return result as T;
}

// ============================================================================
// Typed Observation & CLI Response Contracts
// ============================================================================

export interface GeaiWorldEntityJson {
  id: bigint;
  tag: string;
  pos: [number, number];
  vel: [number, number];
  half: [number, number];
  static?: boolean;
}

export interface GeaiWorldObservation {
  tick: bigint;
  entity_count: number;
  collision_count: number;
  entities: GeaiWorldEntityJson[];
  collisions: Array<{
    entity_a: bigint;
    entity_b: bigint;
    normal: [number, number];
    penetration: number;
  }>;
  anomalies?: unknown[];
}

export interface GeaiGameObservation {
  tick: bigint;
  status: "playing" | "won" | "lost";
  lives: number;
  level: {
    number: number;
    count: number;
    name: string;
    seconds: number;
    seconds_left?: number;
    bounds: [number, number, number, number];
  };
  vars: Record<string, number>;
  message?: string;
  player: {
    id: bigint;
    prefab: string;
    tag: string;
    pos: [number, number];
    size: [number, number];
    vel: [number, number];
    health: number;
    on_ground: boolean;
    facing: [number, number];
    controller: string;
  } | null;
  things_total: number;
  things: Array<{
    id: bigint;
    prefab: string;
    tag: string;
    body: string;
    distance?: number;
    pos: [number, number];
    size: [number, number];
    vel?: [number, number];
    hidden?: boolean;
  }>;
}

export interface GeaiReplEvent {
  event: string;
  ok?: boolean;
  result?: GeaiResultCode;
  entity_id?: bigint;
  tick?: bigint;
  hash?: string;
  entities?: number;
  slot?: number;
  path?: string;
  pos?: [number | null, number | null];
  vel?: [number | null, number | null];
  half?: [number | null, number | null];
  tag?: number;
  message?: string;
  usage?: string;
}

export interface GeaiAgentResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  json: unknown | null;
}

export type GeaiStylePreset =
  | "tactical_clean"
  | "pixel_art"
  | "noir"
  | "cozy_pastel"
  | "retro_crt"
  | "cyberpunk"
  | "custom";

export type GeaiGameTemplate = "topdown" | "platformer" | "fps3d" | "racing3d";

export type GeaiSystemPhase =
  | "input"
  | "ai"
  | "simulation"
  | "physics"
  | "post_physics"
  | "render"
  | "ui";

export type GeaiAssetKind =
  | "hd_hero"
  | "hd_enemy"
  | "hd_orb"
  | "hd_tile"
  | "hd_crate"
  | "brick"
  | "metal"
  | "wood"
  | "grass"
  | "water"
  | "grid"
  | "hero_sheet"
  | "enemy_sheet";

export interface GeaiNewGameOptions {
  template?: GeaiGameTemplate;
  style?: GeaiStylePreset | string;
  is3d?: boolean;
}

export interface GeaiBuildGameOptions {
  config?: string;
  engineInclude?: string;
}

export interface GeaiScaffoldOptions {
  phase: GeaiSystemPhase;
  owner: string;
  is3d?: boolean;
  withShader?: boolean;
}

export interface GeaiAssetGenOptions {
  kind?: GeaiAssetKind;
  vectorJson?: string;
  size?: number;
  style?: GeaiStylePreset | string;
  seed?: bigint | number;
}

export interface GeaiAssetCookOptions {
  tolerance?: number;
  noRemoveBg?: boolean;
  noCrop?: boolean;
  width?: number;
  height?: number;
  pixelArt?: boolean;
}

export interface GeaiAuditVisualOptions {
  frames?: number;
  style?: GeaiStylePreset | string;
}

export interface GeaiQaGateOptions {
  manifests: string;
  scenario: string;
  style?: GeaiStylePreset | string;
  outPath?: string;
  repoRoot?: string;
}

export interface GeaiPackageGameOptions {
  outPath: string;
  assetsDir?: string;
  name?: string;
}

export interface GeaiVerifyConflictsOptions {
  checkFiles?: boolean;
  repoRoot?: string;
  mermaid?: boolean;
}

export interface GeaiModuleRunOptions {
  ticks?: number;
  frames?: number;
  width?: number;
  height?: number;
  debug?: boolean;
  shaderPath?: string;
  style?: GeaiStylePreset | string;
  pak?: string;
  verifyDeterminism?: boolean;
  verifySnapshot?: boolean;
  fuzzTicks?: number;
  seed?: bigint | number;
  recordInputs?: string;
  replayInputs?: string;
  exportWav?: string;
  profile?: boolean;
  trace?: string;
  traceOut?: string;
  som?: boolean;
  somJson?: string;
  multiCam?: boolean;
  debugView?: "lit" | "depth" | "normal" | "wireframe";
  window?: boolean;
  contextWindow?: boolean;
  outPath?: string;
}

export type GeaiAsset3dKind =
  | "pillar"
  | "crate"
  | "tree"
  | "rock"
  | "building"
  | "vehicle"
  | "sword"
  | "character";

export interface GeaiAssetGen3dOptions {
  kind?: GeaiAsset3dKind;
  color?: string;
  scale?: number;
  metallic?: number;
  roughness?: number;
  meshJson?: string;
  previewOut?: string;
}

export interface GeaiLevel3dPreviewOptions {
  outPath: string;
  multiCam?: boolean;
  som?: boolean;
  width?: number;
  height?: number;
  auditVisual?: boolean;
}

export interface GeaiBenchmarkOptions {
  traceOut?: string;
}

export type GeaiSfxKind =
  | "laser"
  | "explosion"
  | "jump"
  | "coin"
  | "hit"
  | "footstep"
  | "engine"
  | "ambient";

export interface GeaiSfxGenOptions {
  kind?: GeaiSfxKind;
  duration?: number;
  seed?: bigint | number;
}

export interface GeaiSessionOpenOptions {
  width?: number;
  height?: number;
  pak?: string;
  style?: GeaiStylePreset | string;
  shader?: string;
}

export interface GeaiSessionStepOptions {
  ticks?: number;
  buttons?: number;
  mouseButtons?: number;
  mouseX?: number;
  mouseY?: number;
  keys?: readonly number[];
  mouseDx?: number;
  mouseDy?: number;
  gamepadButtons?: number;
  gamepadLx?: number;
  gamepadLy?: number;
  gamepadRx?: number;
  gamepadRy?: number;
  gamepadLt?: number;
  gamepadRt?: number;
  text?: string;
}

export interface GeaiSessionScreenshotOptions {
  som?: boolean;
  debug?: boolean;
  multiCam?: boolean;
  debugView?: "lit" | "depth" | "normal" | "wireframe" | string;
}

export interface GeaiRender3dDemoOptions {
  outPath?: string;
  width?: number;
  height?: number;
  objPath?: string;
}

export interface GeaiCheckShaderOptions {
  entry?: string;
  profile?: string;
}

export interface GeaiDiffPngOptions {
  outPath?: string;
  threshold?: number;
}

export type GeaiPlaytestPersona = "explorer" | "combat" | "speedrunner";

export interface GeaiPlaytestBotOptions {
  persona?: GeaiPlaytestPersona;
  ticks?: number;
  seed?: bigint | number;
  visualAudit?: boolean;
  style?: GeaiStylePreset | string;
  outHeatmap?: string;
}

export interface GeaiAssetCook3dOptions {
  outPath: string;
}

export interface GeaiDaemonRequest {
  id?: string | number;
  cmd: string;
  args?: readonly (string | number | boolean)[];
  [key: string]: unknown;
}

export interface GeaiDaemonResponse {
  id?: string | number | null;
  ok?: boolean;
  result?: unknown;
  error?: string | { code?: number; message?: string };
  [key: string]: unknown;
}

export interface GeaiDaemonClientOptions {
  agentPath?: string;
  cwd?: string;
}

export interface GeaiClientOptions {
  cliPath?: string;
  agentPath?: string;
  cwd?: string;
  seed?: bigint | number;
  dt?: number;
  agentTimeoutMs?: number;
}

const DEFAULT_AGENT_TIMEOUT_MS = 30_000;
const MAX_STDERR_BUFFER_CHARS = 32 * 1024;

function assertSingleLineNoNull(value: string, label: string): void {
  if (/[\r\n\0]/.test(value)) {
    throw new Error(`${label} must not contain CR, LF, or NUL characters`);
  }
}

function assertSafePositionalPath(value: string, label: string): void {
  if (value.length === 0) {
    throw new Error(`${label} must not be empty`);
  }
  if (value.includes("\0")) {
    throw new Error(`${label} must not contain NUL characters`);
  }
  if (value.startsWith("-")) {
    throw new Error(`${label} must not start with '-' (flag injection rejected): ${value}`);
  }
}

function normalizeDllList(dlls: string | readonly string[]): string[] {
  const list = typeof dlls === "string" ? [dlls] : [...dlls];
  if (list.length === 0) {
    throw new Error("At least one DLL path is required");
  }
  for (const dll of list) {
    assertSafePositionalPath(dll, "dllPath");
  }
  return list;
}

const SINGLE_PATH_COMMANDS = new Set([
  "style-init",
  "asset-gen",
  "asset-gen-3d",
  "sfx-gen",
  "asset-cook-3d",
  "asset-verify",
  "audit-visual",
  "new-game",
  "build-game",
  "scene-validate",
  "input-validate",
  "level-validate",
  "level3d-validate",
  "level3d-preview",
  "playtest-bot",
  "qa-gate",
  "package",
  "verify-conflicts",
  "module-run",
  "context-dump",
  "check-shader",
  "inspect-dll",
  "benchmark",
  "scaffold",
]);

const TWO_PATH_COMMANDS = new Set([
  "asset-cook",
  "scene-patch",
  "level3d-patch",
  "test-scenario",
  "diff-png",
]);

const PATH_VALUE_FLAGS = new Set([
  "--out",
  "--shader",
  "--pak",
  "--trace",
  "--trace-out",
  "--mesh-json",
  "--preview-out",
  "--manifests",
  "--scenario",
  "--repo-root",
  "--assets",
  "--vector-json",
  "--record-inputs",
  "--replay-inputs",
  "--export-wav",
  "--som-json",
  "--obj",
]);

function validateAgentArgs(args: readonly string[]): void {
  if (args.length === 0) {
    return;
  }
  const cmd = args[0];
  if ((SINGLE_PATH_COMMANDS.has(cmd) || TWO_PATH_COMMANDS.has(cmd)) && args.length >= 2) {
    assertSafePositionalPath(args[1], `${cmd} path`);
  }
  if (TWO_PATH_COMMANDS.has(cmd) && args.length >= 3) {
    assertSafePositionalPath(args[2], `${cmd} second path`);
  }
  for (let i = 1; i < args.length; i++) {
    const flag = args[i];
    if (PATH_VALUE_FLAGS.has(flag) && i + 1 < args.length) {
      assertSafePositionalPath(args[i + 1], flag);
      i++;
    }
  }
}

// ============================================================================
// GeaiClient: Persistent `geai_cli --repl` + `geai_agent` Subprocess Driver
// ============================================================================

export class GeaiClient {
  private readonly cliPath: string;
  private readonly agentPath: string;
  private readonly cwd?: string;
  private readonly seed?: bigint | number;
  private readonly dt?: number;
  private readonly agentTimeoutMs: number;

  private proc: ChildProcessWithoutNullStreams | null = null;
  private rl: ReadlineInterface | null = null;
  private stderrBuffer = "";
  private pending: Array<{
    resolve: (line: string) => void;
    reject: (err: Error) => void;
  }> = [];

  constructor(options: GeaiClientOptions = {}) {
    const ext = process.platform === "win32" ? ".exe" : "";
    this.cliPath = options.cliPath ?? `build/debug/geai_cli${ext}`;
    this.agentPath = options.agentPath ?? `build/debug/geai_agent${ext}`;
    this.cwd = options.cwd;
    this.seed = options.seed;
    this.dt = options.dt;
    this.agentTimeoutMs = options.agentTimeoutMs ?? DEFAULT_AGENT_TIMEOUT_MS;
  }

  /** Rolling tail of stderr captured from the running `geai_cli --repl` child process. */
  get stderr(): string {
    return this.stderrBuffer;
  }

  /** Launches `geai_cli --repl` in the background. */
  start(): void {
    if (this.proc) {
      return;
    }
    this.stderrBuffer = "";
    const args: string[] = ["--repl"];
    if (this.seed !== undefined) {
      args.push("--seed", String(this.seed));
    }
    if (this.dt !== undefined) {
      args.push("--dt", String(this.dt));
    }
    const child = spawn(this.cliPath, args, {
      cwd: this.cwd,
      stdio: ["pipe", "pipe", "pipe"],
    });

    // Continuously drain stderr into a capped rolling buffer so >64 KB output cannot deadlock the child.
    child.stderr?.on("data", (chunk: Buffer | string) => {
      const text = typeof chunk === "string" ? chunk : chunk.toString("utf8");
      this.stderrBuffer += text;
      if (this.stderrBuffer.length > MAX_STDERR_BUFFER_CHARS) {
        this.stderrBuffer = this.stderrBuffer.slice(-MAX_STDERR_BUFFER_CHARS);
      }
    });

    const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
    rl.on("line", (line) => {
      const waiter = this.pending.shift();
      if (waiter) {
        waiter.resolve(line);
      }
    });

    child.on("exit", (code, signal) => {
      const err = new Error(`geai_cli exited (code=${code}, signal=${signal})`);
      while (this.pending.length > 0) {
        this.pending.shift()?.reject(err);
      }
      this.proc = null;
      this.rl = null;
    });

    child.on("error", (err) => {
      while (this.pending.length > 0) {
        this.pending.shift()?.reject(err);
      }
      this.proc = null;
      this.rl = null;
    });

    this.proc = child;
    this.rl = rl;
  }

  /** Sends one raw REPL line and returns the parsed BigInt-safe JSON response. */
  async sendRaw<T = GeaiReplEvent>(line: string): Promise<T> {
    assertSingleLineNoNull(line, "REPL command line");
    if (!this.proc) {
      this.start();
    }
    const proc = this.proc;
    if (!proc) {
      throw new Error("Failed to start geai_cli --repl");
    }
    const raw = await new Promise<string>((resolve, reject) => {
      this.pending.push({ resolve, reject });
      proc.stdin.write(`${line}\n`, (err) => {
        if (err) {
          const idx = this.pending.findIndex((p) => p.resolve === resolve);
          if (idx >= 0) {
            this.pending.splice(idx, 1);
          }
          reject(err);
        }
      });
    });
    return parseGeaiJson<T>(raw);
  }

  async spawnEntity(
    x: number,
    y: number,
    vx = 0,
    vy = 0,
    halfW = 0.5,
    halfH = 0.5,
    tag: GeaiEntityTagValue = GeaiEntityTag.NONE,
    isStatic = false,
  ): Promise<GeaiReplEvent> {
    return this.sendRaw(`spawn ${x} ${y} ${vx} ${vy} ${halfW} ${halfH} ${tag} ${isStatic ? 1 : 0}`);
  }

  async destroyEntity(entityId: bigint | number): Promise<GeaiReplEvent> {
    return this.sendRaw(`destroy ${entityId}`);
  }

  async getEntity(entityId: bigint | number): Promise<GeaiReplEvent> {
    return this.sendRaw(`get ${entityId}`);
  }

  async setPosition(entityId: bigint | number, x: number, y: number): Promise<GeaiReplEvent> {
    return this.sendRaw(`position ${entityId} ${x} ${y}`);
  }

  async setVelocity(entityId: bigint | number, vx: number, vy: number): Promise<GeaiReplEvent> {
    return this.sendRaw(`velocity ${entityId} ${vx} ${vy}`);
  }

  async step(ticks = 1, dt?: number): Promise<GeaiReplEvent> {
    return this.sendRaw(dt !== undefined ? `step ${ticks} ${dt}` : `step ${ticks}`);
  }

  async saveSnapshot(slot = 0): Promise<GeaiReplEvent> {
    return this.sendRaw(`save ${slot}`);
  }

  async restoreSnapshot(slot = 0): Promise<GeaiReplEvent> {
    return this.sendRaw(`restore ${slot}`);
  }

  async stateHash(): Promise<GeaiReplEvent> {
    return this.sendRaw("hash");
  }

  async observe(): Promise<GeaiWorldObservation> {
    return this.sendRaw<GeaiWorldObservation>("observe");
  }

  async renderPpm(path?: string): Promise<GeaiReplEvent> {
    if (path !== undefined) {
      assertSingleLineNoNull(path, "renderPpm path");
      return this.sendRaw(`render ${path}`);
    }
    return this.sendRaw("render");
  }

  /** Gracefully stops `geai_cli --repl`. */
  async close(): Promise<void> {
    if (!this.proc) {
      return;
    }
    try {
      await this.sendRaw("quit");
    } catch {
      // Process may already have exited.
    }
    this.rl?.close();
    this.proc?.kill();
    this.rl = null;
    this.proc = null;
  }

  // --------------------------------------------------------------------------
  // `geai_agent` Gatekeeper & Headless GPU Commands
  // --------------------------------------------------------------------------

  async runAgent(args: string[], timeoutMs?: number): Promise<GeaiAgentResult> {
    validateAgentArgs(args);
    const timeout = timeoutMs ?? this.agentTimeoutMs;
    try {
      const { stdout, stderr } = await execFileAsync(this.agentPath, args, {
        cwd: this.cwd,
        maxBuffer: 16 * 1024 * 1024,
        timeout,
      });
      return {
        exitCode: 0,
        stdout,
        stderr,
        json: tryParseJson(stdout),
      };
    } catch (err: unknown) {
      const e = err as { code?: number; stdout?: string; stderr?: string };
      const stdout = e.stdout ?? "";
      return {
        exitCode: typeof e.code === "number" ? e.code : 1,
        stdout,
        stderr: e.stderr ?? String(err),
        json: tryParseJson(stdout),
      };
    }
  }

  capabilities(): Promise<GeaiAgentResult> {
    return this.runAgent(["capabilities"]);
  }

  styleInit(outPath: string, preset?: GeaiStylePreset): Promise<GeaiAgentResult> {
    assertSafePositionalPath(outPath, "outPath");
    const args = ["style-init", outPath];
    if (preset !== undefined) {
      args.push("--preset", preset);
    }
    return this.runAgent(args);
  }

  newGame(dir: string, name: string, options: GeaiNewGameOptions = {}): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dir, "dir");
    const args = ["new-game", dir, "--name", name];
    if (options.template !== undefined) {
      args.push("--template", options.template);
    }
    if (options.style !== undefined) {
      args.push("--style", options.style);
    }
    if (options.is3d) {
      args.push("--3d");
    }
    return this.runAgent(args);
  }

  buildGame(dir: string, options: GeaiBuildGameOptions = {}): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dir, "dir");
    const args = ["build-game", dir];
    if (options.config !== undefined) {
      args.push("--config", options.config);
    }
    if (options.engineInclude !== undefined) {
      assertSafePositionalPath(options.engineInclude, "engineInclude");
      args.push("--engine-include", options.engineInclude);
    }
    return this.runAgent(args);
  }

  scaffold(dir: string, name: string, options: GeaiScaffoldOptions): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dir, "dir");
    assertSafePositionalPath(name, "name");
    const args = ["scaffold", dir, name, "--phase", options.phase, "--owner", options.owner];
    if (options.is3d) {
      args.push("--3d");
    }
    if (options.withShader) {
      args.push("--with-shader");
    }
    return this.runAgent(args);
  }

  assetGen(outPath: string, options: GeaiAssetGenOptions = {}): Promise<GeaiAgentResult> {
    assertSafePositionalPath(outPath, "outPath");
    const args = ["asset-gen", outPath];
    if (options.kind !== undefined) {
      args.push("--kind", options.kind);
    }
    if (options.vectorJson !== undefined) {
      assertSafePositionalPath(options.vectorJson, "vectorJson");
      args.push("--vector-json", options.vectorJson);
    }
    if (options.size !== undefined) {
      args.push("--size", String(options.size));
    }
    if (options.style !== undefined) {
      args.push("--style", options.style);
    }
    if (options.seed !== undefined) {
      args.push("--seed", String(options.seed));
    }
    return this.runAgent(args);
  }

  assetCook(
    inPath: string,
    outPath: string,
    options: GeaiAssetCookOptions = {},
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(inPath, "inPath");
    assertSafePositionalPath(outPath, "outPath");
    const args = ["asset-cook", inPath, outPath];
    if (options.tolerance !== undefined) {
      args.push("--tolerance", String(options.tolerance));
    }
    if (options.noRemoveBg) {
      args.push("--no-remove-bg");
    }
    if (options.noCrop) {
      args.push("--no-crop");
    }
    if (options.width !== undefined) {
      args.push("--width", String(options.width));
    }
    if (options.height !== undefined) {
      args.push("--height", String(options.height));
    }
    if (options.pixelArt) {
      args.push("--pixel-art");
    }
    return this.runAgent(args);
  }

  assetVerify(manifestPath: string, repoRoot?: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(manifestPath, "manifestPath");
    const args = ["asset-verify", manifestPath];
    if (repoRoot !== undefined) {
      assertSafePositionalPath(repoRoot, "repoRoot");
      args.push("--repo-root", repoRoot);
    }
    return this.runAgent(args);
  }

  auditVisual(imagePath: string, options: GeaiAuditVisualOptions = {}): Promise<GeaiAgentResult> {
    assertSafePositionalPath(imagePath, "imagePath");
    const args = ["audit-visual", imagePath];
    if (options.frames !== undefined) {
      args.push("--frames", String(options.frames));
    }
    if (options.style !== undefined) {
      args.push("--style", options.style);
    }
    return this.runAgent(args);
  }

  sceneValidate(scenePath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(scenePath, "scenePath");
    return this.runAgent(["scene-validate", scenePath]);
  }

  scenePatch(scenePath: string, patchPath: string, outPath?: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(scenePath, "scenePath");
    assertSafePositionalPath(patchPath, "patchPath");
    const args = ["scene-patch", scenePath, patchPath];
    if (outPath !== undefined) {
      assertSafePositionalPath(outPath, "outPath");
      args.push("--out", outPath);
    }
    return this.runAgent(args);
  }

  inputValidate(inputMapPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(inputMapPath, "inputMapPath");
    return this.runAgent(["input-validate", inputMapPath]);
  }

  levelValidate(levelPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(levelPath, "levelPath");
    return this.runAgent(["level-validate", levelPath]);
  }

  level3dValidate(level3dPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(level3dPath, "level3dPath");
    return this.runAgent(["level3d-validate", level3dPath]);
  }

  level3dPreview(
    level3dPath: string,
    options: GeaiLevel3dPreviewOptions,
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(level3dPath, "level3dPath");
    assertSafePositionalPath(options.outPath, "outPath");
    const args = ["level3d-preview", level3dPath, "--out", options.outPath];
    if (options.multiCam) {
      args.push("--multi-cam");
    }
    if (options.som) {
      args.push("--som");
    }
    if (options.width !== undefined) {
      args.push("--width", String(options.width));
    }
    if (options.height !== undefined) {
      args.push("--height", String(options.height));
    }
    if (options.auditVisual) {
      args.push("--audit-visual");
    }
    return this.runAgent(args);
  }

  level3dPatch(
    level3dPath: string,
    patchPath: string,
    outPath?: string,
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(level3dPath, "level3dPath");
    assertSafePositionalPath(patchPath, "patchPath");
    const args = ["level3d-patch", level3dPath, patchPath];
    if (outPath !== undefined) {
      assertSafePositionalPath(outPath, "outPath");
      args.push("--out", outPath);
    }
    return this.runAgent(args);
  }

  testScenario(dllPath: string, scenarioPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dllPath, "dllPath");
    assertSafePositionalPath(scenarioPath, "scenarioPath");
    return this.runAgent(["test-scenario", dllPath, scenarioPath]);
  }

  qaGate(dllPath: string, options: GeaiQaGateOptions): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dllPath, "dllPath");
    assertSafePositionalPath(options.manifests, "manifests");
    assertSafePositionalPath(options.scenario, "scenario");
    const args = [
      "qa-gate",
      dllPath,
      "--manifests",
      options.manifests,
      "--scenario",
      options.scenario,
    ];
    if (options.style !== undefined) {
      args.push("--style", options.style);
    }
    if (options.outPath !== undefined) {
      assertSafePositionalPath(options.outPath, "outPath");
      args.push("--out", options.outPath);
    }
    if (options.repoRoot !== undefined) {
      assertSafePositionalPath(options.repoRoot, "repoRoot");
      args.push("--repo-root", options.repoRoot);
    }
    return this.runAgent(args);
  }

  packageGame(dllPath: string, options: GeaiPackageGameOptions): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dllPath, "dllPath");
    assertSafePositionalPath(options.outPath, "outPath");
    const args = ["package", dllPath, "--out", options.outPath];
    if (options.assetsDir !== undefined) {
      assertSafePositionalPath(options.assetsDir, "assetsDir");
      args.push("--assets", options.assetsDir);
    }
    if (options.name !== undefined) {
      args.push("--name", options.name);
    }
    return this.runAgent(args);
  }

  verifyConflicts(
    manifestDir: string,
    options: GeaiVerifyConflictsOptions = {},
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(manifestDir, "manifestDir");
    const args = ["verify-conflicts", manifestDir];
    if (options.checkFiles) {
      args.push("--check-files");
    }
    if (options.repoRoot !== undefined) {
      assertSafePositionalPath(options.repoRoot, "repoRoot");
      args.push("--repo-root", options.repoRoot);
    }
    if (options.mermaid) {
      args.push("--mermaid");
    }
    return this.runAgent(args);
  }

  moduleRun(
    dlls: string | readonly string[],
    options: GeaiModuleRunOptions = {},
  ): Promise<GeaiAgentResult> {
    const args = ["module-run", ...normalizeDllList(dlls)];
    if (options.ticks !== undefined) {
      args.push("--ticks", String(options.ticks));
    }
    if (options.frames !== undefined) {
      args.push("--frames", String(options.frames));
    }
    if (options.width !== undefined) {
      args.push("--width", String(options.width));
    }
    if (options.height !== undefined) {
      args.push("--height", String(options.height));
    }
    if (options.debug) {
      args.push("--debug");
    }
    if (options.shaderPath !== undefined) {
      assertSafePositionalPath(options.shaderPath, "shaderPath");
      args.push("--shader", options.shaderPath);
    }
    if (options.style !== undefined) {
      args.push("--style", options.style);
    }
    if (options.pak !== undefined) {
      assertSafePositionalPath(options.pak, "pak");
      args.push("--pak", options.pak);
    }
    if (options.verifyDeterminism) {
      args.push("--verify-determinism");
    }
    if (options.verifySnapshot) {
      args.push("--verify-snapshot");
    }
    if (options.fuzzTicks !== undefined) {
      args.push("--fuzz-ticks", String(options.fuzzTicks));
    }
    if (options.seed !== undefined) {
      args.push("--seed", String(options.seed));
    }
    if (options.recordInputs !== undefined) {
      assertSafePositionalPath(options.recordInputs, "recordInputs");
      args.push("--record-inputs", options.recordInputs);
    }
    if (options.replayInputs !== undefined) {
      assertSafePositionalPath(options.replayInputs, "replayInputs");
      args.push("--replay-inputs", options.replayInputs);
    }
    if (options.exportWav !== undefined) {
      assertSafePositionalPath(options.exportWav, "exportWav");
      args.push("--export-wav", options.exportWav);
    }
    if (options.profile) {
      args.push("--profile");
    }
    if (options.trace !== undefined) {
      assertSafePositionalPath(options.trace, "trace");
      args.push("--trace", options.trace);
    }
    if (options.traceOut !== undefined) {
      assertSafePositionalPath(options.traceOut, "traceOut");
      args.push("--trace-out", options.traceOut);
    }
    if (options.som) {
      args.push("--som");
    }
    if (options.somJson !== undefined) {
      assertSafePositionalPath(options.somJson, "somJson");
      args.push("--som-json", options.somJson);
    }
    if (options.multiCam) {
      args.push("--multi-cam");
    }
    if (options.debugView !== undefined) {
      args.push("--debug-view", options.debugView);
    }
    if (options.window) {
      args.push("--window");
    }
    if (options.contextWindow) {
      args.push("--context-window");
    }
    if (options.outPath !== undefined) {
      assertSafePositionalPath(options.outPath, "outPath");
      args.push("--out", options.outPath);
    }
    return this.runAgent(args);
  }

  contextDump(dlls: string | readonly string[], ticks?: number): Promise<GeaiAgentResult> {
    const args = ["context-dump", ...normalizeDllList(dlls)];
    if (ticks !== undefined) {
      args.push("--ticks", String(ticks));
    }
    return this.runAgent(args);
  }

  render3dDemo(options: string | GeaiRender3dDemoOptions = {}): Promise<GeaiAgentResult> {
    const opts: GeaiRender3dDemoOptions =
      typeof options === "string" ? { outPath: options } : options;
    const args = ["render-3d-demo"];
    if (opts.outPath !== undefined) {
      assertSafePositionalPath(opts.outPath, "outPath");
      args.push("--out", opts.outPath);
    }
    if (opts.width !== undefined) {
      args.push("--width", String(opts.width));
    }
    if (opts.height !== undefined) {
      args.push("--height", String(opts.height));
    }
    if (opts.objPath !== undefined) {
      assertSafePositionalPath(opts.objPath, "objPath");
      args.push("--obj", opts.objPath);
    }
    return this.runAgent(args);
  }

  checkShader(hlslPath: string, options: GeaiCheckShaderOptions = {}): Promise<GeaiAgentResult> {
    assertSafePositionalPath(hlslPath, "shaderPath");
    const args = ["check-shader", hlslPath];
    if (options.entry !== undefined) {
      args.push("--entry", options.entry);
    }
    if (options.profile !== undefined) {
      args.push("--profile", options.profile);
    }
    return this.runAgent(args);
  }

  diffPng(
    aPath: string,
    bPath: string,
    options: GeaiDiffPngOptions = {},
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(aPath, "aPath");
    assertSafePositionalPath(bPath, "bPath");
    const args = ["diff-png", aPath, bPath];
    if (options.outPath !== undefined) {
      assertSafePositionalPath(options.outPath, "outPath");
      args.push("--out", options.outPath);
    }
    if (options.threshold !== undefined) {
      args.push("--threshold", String(options.threshold));
    }
    return this.runAgent(args);
  }

  inspectDll(dllPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dllPath, "dllPath");
    return this.runAgent(["inspect-dll", dllPath]);
  }

  benchmark(
    dlls: string | readonly string[],
    ticks?: number,
    options: GeaiBenchmarkOptions = {},
  ): Promise<GeaiAgentResult> {
    const args = ["benchmark", ...normalizeDllList(dlls)];
    if (ticks !== undefined) {
      args.push("--ticks", String(ticks));
    }
    if (options.traceOut !== undefined) {
      assertSafePositionalPath(options.traceOut, "traceOut");
      args.push("--trace-out", options.traceOut);
    }
    return this.runAgent(args);
  }

  playtestBot(
    dllPath: string,
    options: GeaiPlaytestBotOptions = {},
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dllPath, "dllPath");
    const args = ["playtest-bot", dllPath];
    if (options.persona !== undefined) {
      args.push("--persona", options.persona);
    }
    if (options.ticks !== undefined) {
      args.push("--ticks", String(options.ticks));
    }
    if (options.seed !== undefined) {
      args.push("--seed", String(options.seed));
    }
    if (options.visualAudit) {
      args.push("--visual-audit");
    }
    if (options.style !== undefined) {
      args.push("--style", options.style);
    }
    if (options.outHeatmap !== undefined) {
      assertSafePositionalPath(options.outHeatmap, "outHeatmap");
      args.push("--out", options.outHeatmap);
    }
    return this.runAgent(args);
  }

  assetCook3d(
    inGlbPath: string,
    options: string | GeaiAssetCook3dOptions,
  ): Promise<GeaiAgentResult> {
    const outPath = typeof options === "string" ? options : options.outPath;
    assertSafePositionalPath(inGlbPath, "inGlbPath");
    assertSafePositionalPath(outPath, "outPath");
    return this.runAgent(["asset-cook-3d", inGlbPath, "--out", outPath]);
  }

  assetGen3d(
    outPath: string,
    options: GeaiAssetGen3dOptions = {},
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(outPath, "outPath");
    const args = ["asset-gen-3d", outPath];
    if (options.kind !== undefined) {
      args.push("--kind", options.kind);
    }
    if (options.color !== undefined) {
      args.push("--color", options.color);
    }
    if (options.scale !== undefined) {
      args.push("--scale", String(options.scale));
    }
    if (options.metallic !== undefined) {
      args.push("--metallic", String(options.metallic));
    }
    if (options.roughness !== undefined) {
      args.push("--roughness", String(options.roughness));
    }
    if (options.meshJson !== undefined) {
      assertSafePositionalPath(options.meshJson, "meshJson");
      args.push("--mesh-json", options.meshJson);
    }
    if (options.previewOut !== undefined) {
      assertSafePositionalPath(options.previewOut, "previewOut");
      args.push("--preview-out", options.previewOut);
    }
    return this.runAgent(args);
  }

  sfxGen(
    outPath: string,
    options: GeaiSfxGenOptions = {},
  ): Promise<GeaiAgentResult> {
    assertSafePositionalPath(outPath, "outPath");
    const args = ["sfx-gen", outPath];
    if (options.kind !== undefined) {
      args.push("--kind", options.kind);
    }
    if (options.duration !== undefined) {
      args.push("--duration", String(options.duration));
    }
    if (options.seed !== undefined) {
      args.push("--seed", String(options.seed));
    }
    return this.runAgent(args);
  }
}

// ============================================================================
// GeaiDaemonClient: Persistent `geai_agent daemon` JSON-RPC Client
// ============================================================================

export class GeaiDaemonClient {
  private readonly agentPath: string;
  private readonly cwd?: string;

  private proc: ChildProcessWithoutNullStreams | null = null;
  private rl: ReadlineInterface | null = null;
  private stderrBuffer = "";
  private nextId = 1;
  private pendingById = new Map<
    string,
    {
      resolve: (resp: unknown) => void;
      reject: (err: Error) => void;
    }
  >();
  private pendingUnkeyed: Array<{
    resolve: (resp: unknown) => void;
    reject: (err: Error) => void;
  }> = [];

  private rejectAllPending(err: Error): void {
    for (const waiter of this.pendingById.values()) {
      waiter.reject(err);
    }
    this.pendingById.clear();
    while (this.pendingUnkeyed.length > 0) {
      this.pendingUnkeyed.shift()?.reject(err);
    }
  }

  constructor(options: GeaiDaemonClientOptions = {}) {
    const ext = process.platform === "win32" ? ".exe" : "";
    this.agentPath = options.agentPath ?? `build/debug/geai_agent${ext}`;
    this.cwd = options.cwd;
  }

  /** Rolling tail of stderr captured from the running `geai_agent daemon` process. */
  get stderr(): string {
    return this.stderrBuffer;
  }

  /** Launches `geai_agent daemon` over persistent stdin/stdout pipes. */
  start(): void {
    if (this.proc) {
      return;
    }
    this.stderrBuffer = "";
    const child = spawn(this.agentPath, ["daemon"], {
      cwd: this.cwd,
      stdio: ["pipe", "pipe", "pipe"],
    });

    child.stderr?.on("data", (chunk: Buffer | string) => {
      const text = typeof chunk === "string" ? chunk : chunk.toString("utf8");
      this.stderrBuffer += text;
      if (this.stderrBuffer.length > MAX_STDERR_BUFFER_CHARS) {
        this.stderrBuffer = this.stderrBuffer.slice(-MAX_STDERR_BUFFER_CHARS);
      }
    });

    const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
    rl.on("line", (line) => {
      let parsed: unknown;
      try {
        parsed = parseGeaiJson(line);
      } catch (err) {
        const parseErr = err instanceof Error ? err : new Error(String(err));
        const unkeyed = this.pendingUnkeyed.shift();
        if (unkeyed) {
          unkeyed.reject(parseErr);
        } else {
          const first = this.pendingById.entries().next();
          if (!first.done) {
            this.pendingById.delete(first.value[0]);
            first.value[1].reject(parseErr);
          }
        }
        return;
      }

      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const idVal = (parsed as { id?: unknown }).id;
        if (idVal !== undefined && idVal !== null) {
          const key = String(idVal);
          const waiter = this.pendingById.get(key);
          if (waiter) {
            this.pendingById.delete(key);
            waiter.resolve(parsed);
            return;
          }
        }
      }

      const unkeyed = this.pendingUnkeyed.shift();
      if (unkeyed) {
        unkeyed.resolve(parsed);
        return;
      }
      const first = this.pendingById.entries().next();
      if (!first.done) {
        this.pendingById.delete(first.value[0]);
        first.value[1].resolve(parsed);
      }
    });

    child.on("exit", (code, signal) => {
      const err = new Error(`geai_agent daemon exited (code=${code}, signal=${signal})`);
      this.rejectAllPending(err);
      this.proc = null;
      this.rl = null;
    });

    child.on("error", (err) => {
      this.rejectAllPending(err);
      this.proc = null;
      this.rl = null;
    });

    this.proc = child;
    this.rl = rl;
  }

  /** Sends a JSON-RPC request line and parses the newline-delimited JSON response. */
  async send<T = GeaiDaemonResponse>(req: GeaiDaemonRequest): Promise<T> {
    if (!this.proc) {
      this.start();
    }
    const proc = this.proc;
    if (!proc) {
      throw new Error("Failed to start geai_agent daemon");
    }
    const payload: GeaiDaemonRequest =
      req.id === undefined ? { ...req, id: this.nextId++ } : req;
    const encoded = JSON.stringify(payload);
    assertSingleLineNoNull(encoded, "JSON-RPC daemon request");
    const key = payload.id !== undefined && payload.id !== null ? String(payload.id) : null;
    if (key !== null && this.pendingById.has(key)) {
      throw new Error(`Duplicate in-flight daemon request id: ${key}`);
    }

    const parsed = await new Promise<unknown>((resolve, reject) => {
      const waiter = { resolve, reject };
      if (key !== null) {
        this.pendingById.set(key, waiter);
      } else {
        this.pendingUnkeyed.push(waiter);
      }
      proc.stdin.write(`${encoded}\n`, (err) => {
        if (err) {
          if (key !== null) {
            this.pendingById.delete(key);
          } else {
            const idx = this.pendingUnkeyed.indexOf(waiter);
            if (idx >= 0) {
              this.pendingUnkeyed.splice(idx, 1);
            }
          }
          reject(err);
        }
      });
    });
    return parsed as T;
  }

  /** Sends a `ping` health check to the daemon. */
  ping(): Promise<GeaiDaemonResponse> {
    return this.send<GeaiDaemonResponse>({ cmd: "ping" });
  }

  /** Executes any `geai_agent` subcommand through the persistent daemon. */
  async exec<T = GeaiDaemonResponse>(
    subcommand: string | readonly string[],
    args: readonly string[] = [],
    unwrap = true,
  ): Promise<T> {
    const cmdArgs =
      typeof subcommand === "string"
        ? [subcommand, ...args]
        : [...subcommand, ...args];
    const resp = await this.send<GeaiDaemonResponse>({ cmd: "exec", args: cmdArgs });
    if (
      unwrap &&
      resp &&
      resp.ok === true &&
      typeof resp.result === "object" &&
      resp.result !== null &&
      !Array.isArray(resp.result)
    ) {
      return resp.result as T;
    }
    return resp as T;
  }

  /** Opens an interactive gameplay DLL session in the daemon. */
  sessionOpen(
    dllPath: string,
    options: GeaiSessionOpenOptions = {},
  ): Promise<GeaiDaemonResponse> {
    const req: GeaiDaemonRequest = { cmd: "session_open", dll: dllPath };
    if (options.width !== undefined) {
      req.width = options.width;
    }
    if (options.height !== undefined) {
      req.height = options.height;
    }
    if (options.pak !== undefined) {
      req.pak = options.pak;
    }
    if (options.style !== undefined) {
      req.style = options.style;
    }
    if (options.shader !== undefined) {
      req.shader = options.shader;
    }
    return this.send<GeaiDaemonResponse>(req);
  }

  /** Advances the active daemon session by fixed ticks with optional inputs. */
  sessionStep(options: GeaiSessionStepOptions = {}): Promise<GeaiDaemonResponse> {
    const req: GeaiDaemonRequest = { cmd: "session_step" };
    if (options.ticks !== undefined) {
      req.ticks = options.ticks;
    }
    if (options.buttons !== undefined) {
      req.buttons = options.buttons;
    }
    if (options.mouseButtons !== undefined) {
      req.mouse_buttons = options.mouseButtons;
    }
    if (options.mouseX !== undefined) {
      req.mouse_x = options.mouseX;
    }
    if (options.mouseY !== undefined) {
      req.mouse_y = options.mouseY;
    }
    if (options.keys !== undefined) {
      req.keys = [...options.keys];
    }
    if (options.mouseDx !== undefined) {
      req.mouse_dx = options.mouseDx;
    }
    if (options.mouseDy !== undefined) {
      req.mouse_dy = options.mouseDy;
    }
    if (options.gamepadButtons !== undefined) {
      req.gamepad_buttons = options.gamepadButtons;
    }
    if (options.gamepadLx !== undefined) {
      req.gamepad_lx = options.gamepadLx;
    }
    if (options.gamepadLy !== undefined) {
      req.gamepad_ly = options.gamepadLy;
    }
    if (options.gamepadRx !== undefined) {
      req.gamepad_rx = options.gamepadRx;
    }
    if (options.gamepadRy !== undefined) {
      req.gamepad_ry = options.gamepadRy;
    }
    if (options.gamepadLt !== undefined) {
      req.gamepad_lt = options.gamepadLt;
    }
    if (options.gamepadRt !== undefined) {
      req.gamepad_rt = options.gamepadRt;
    }
    if (options.text !== undefined) {
      req.text = options.text;
    }
    return this.send<GeaiDaemonResponse>(req);
  }

  /** Inspects the current state, metrics, and entity metadata of the active session. */
  sessionInspect(): Promise<GeaiDaemonResponse> {
    return this.send<GeaiDaemonResponse>({ cmd: "session_inspect" });
  }

  /** Captures a headless PNG screenshot of the active session with optional SoM/debug overlays. */
  sessionScreenshot(
    outPath: string,
    options: GeaiSessionScreenshotOptions = {},
  ): Promise<GeaiDaemonResponse> {
    const req: GeaiDaemonRequest = { cmd: "session_screenshot", out: outPath };
    if (options.som) {
      req.som = true;
    }
    if (options.debug) {
      req.debug = true;
    }
    if (options.multiCam) {
      req.multi_cam = true;
    }
    if (options.debugView !== undefined) {
      req.debug_view = options.debugView;
    }
    return this.send<GeaiDaemonResponse>(req);
  }

  /** Saves a rollback snapshot of the active session. */
  sessionSnapshotSave(): Promise<GeaiDaemonResponse> {
    return this.send<GeaiDaemonResponse>({ cmd: "session_snapshot_save" });
  }

  /** Restores the previously saved snapshot of the active session. */
  sessionSnapshotRestore(): Promise<GeaiDaemonResponse> {
    return this.send<GeaiDaemonResponse>({ cmd: "session_snapshot_restore" });
  }

  /** Closes the active interactive session in the daemon. */
  sessionClose(): Promise<GeaiDaemonResponse> {
    return this.send<GeaiDaemonResponse>({ cmd: "session_close" });
  }

  /** Sends `{"cmd":"quit"}` and gracefully closes the daemon subprocess. */
  async quit(): Promise<GeaiDaemonResponse> {
    try {
      return await this.send<GeaiDaemonResponse>({ cmd: "quit" });
    } finally {
      await this.close();
    }
  }

  /** Closes stdin and terminates the daemon subprocess cleanly. */
  async close(): Promise<void> {
    if (!this.proc) {
      return;
    }
    const proc = this.proc;
    this.rl?.close();
    this.rl = null;
    this.proc = null;
    try {
      proc.stdin.end();
    } catch {
      // Stdin may already be closed.
    }
    proc.kill();
    const err = new Error("geai_agent daemon closed");
    this.rejectAllPending(err);
  }
}

function tryParseJson(text: string): unknown | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) {
    return null;
  }
  try {
    return parseGeaiJson(trimmed);
  } catch {
    return null;
  }
}

// ============================================================================
// Direct FFI Symbol Declarations for `geai.dll` (Bun `bun:ffi` / Node FFI)
// ============================================================================

export type GeaiFfiType =
  | "void"
  | "ptr"
  | "cstring"
  | "i32"
  | "u32"
  | "u64"
  | "f32"
  | "u8"
  | "usize";

export interface GeaiFfiSignature {
  readonly args: readonly GeaiFfiType[];
  readonly returns: GeaiFfiType;
}

/**
 * Complete C ABI symbol table for `geai.dll` matching `engine/include/geai/engine_api.h`.
 * Pass directly to `dlopen("geai.dll", GEAI_FFI_SYMBOLS)` in Bun (`bun:ffi`).
 */
export const GEAI_FFI_SYMBOLS = {
  // Error reporting & ABI versioning
  geai_api_version: { args: [], returns: "u32" },
  geai_last_error: { args: [], returns: "cstring" },

  // World lifecycle & entities
  geai_world_create: { args: ["ptr"], returns: "ptr" },
  geai_world_destroy: { args: ["ptr"], returns: "void" },
  geai_spawn_entity: { args: ["ptr", "ptr"], returns: "u64" },
  geai_destroy_entity: { args: ["ptr", "u64"], returns: "i32" },
  geai_get_entity: { args: ["ptr", "u64", "ptr"], returns: "i32" },
  geai_set_entity_position: { args: ["ptr", "u64", "f32", "f32"], returns: "i32" },
  geai_set_entity_velocity: { args: ["ptr", "u64", "f32", "f32"], returns: "i32" },
  geai_add_entity_velocity: { args: ["ptr", "u64", "f32", "f32"], returns: "i32" },
  geai_add_entity_impulse: { args: ["ptr", "u64", "f32", "f32"], returns: "i32" },
  geai_set_entity_active: { args: ["ptr", "u64", "u8"], returns: "i32" },
  geai_list_entities: { args: ["ptr", "u32", "u32", "ptr", "u32", "ptr"], returns: "i32" },
  geai_raycast: { args: ["ptr", "f32", "f32", "f32", "f32", "f32", "u32", "u64", "ptr"], returns: "i32" },
  geai_query_box: { args: ["ptr", "f32", "f32", "f32", "f32", "u32", "u64", "ptr", "u32", "ptr"], returns: "i32" },
  geai_step: { args: ["ptr", "u32", "f32"], returns: "i32" },
  geai_world_step_batch: { args: ["ptr", "u32", "f32", "u32"], returns: "i32" },
  geai_list_collisions: { args: ["ptr", "u32", "ptr", "u32", "ptr"], returns: "i32" },
  geai_snapshot_save: { args: ["ptr", "u32"], returns: "i32" },
  geai_snapshot_restore: { args: ["ptr", "u32"], returns: "i32" },
  geai_state_hash: { args: ["ptr"], returns: "u64" },
  geai_world_tick: { args: ["ptr"], returns: "u64" },
  geai_world_entity_count: { args: ["ptr"], returns: "u32" },
  geai_observe_json: { args: ["ptr", "ptr", "usize", "ptr"], returns: "i32" },
  geai_render_ppm: { args: ["ptr", "ptr", "cstring"], returns: "i32" },

  // Blueprint inspection
  geai_blueprint_validate: { args: ["ptr", "usize", "ptr", "ptr", "usize", "ptr"], returns: "i32" },
  geai_blueprint_reference: { args: ["ptr", "usize", "ptr"], returns: "i32" },
  geai_blueprint_example: { args: ["ptr", "usize", "ptr"], returns: "i32" },

  // Game lifecycle, hot-reload, levels, variables, audio, observation, rendering, snapshots, playtest
  geai_game_create: { args: ["ptr", "usize", "ptr", "ptr", "usize", "ptr"], returns: "i32" },
  geai_game_destroy: { args: ["ptr"], returns: "void" },
  geai_game_hot_reload: { args: ["ptr", "ptr", "usize", "ptr", "usize", "ptr"], returns: "i32" },
  geai_game_restart: { args: ["ptr"], returns: "i32" },
  geai_game_load_level: { args: ["ptr", "u32"], returns: "i32" },
  geai_game_step: { args: ["ptr", "u32", "u32", "f32", "f32", "ptr"], returns: "i32" },
  geai_game_step_batch: { args: ["ptr", "ptr", "u32", "u32"], returns: "i32" },
  geai_game_info: { args: ["ptr", "ptr"], returns: "i32" },
  geai_game_variable: { args: ["ptr", "cstring", "ptr"], returns: "i32" },
  geai_game_set_variable: { args: ["ptr", "cstring", "i32"], returns: "i32" },
  geai_game_poll_audio_pcm: { args: ["ptr", "ptr", "u32"], returns: "i32" },
  geai_game_state_hash: { args: ["ptr"], returns: "u64" },
  geai_game_observe_json: { args: ["ptr", "f32", "u32", "ptr", "usize", "ptr"], returns: "i32" },
  geai_game_render: { args: ["ptr", "u32", "u32", "ptr", "usize"], returns: "i32" },
  geai_game_pixel_to_world: { args: ["ptr", "u32", "u32", "f32", "f32", "ptr", "ptr"], returns: "i32" },
  geai_game_snapshot_save: { args: ["ptr", "u32"], returns: "i32" },
  geai_game_snapshot_restore: { args: ["ptr", "u32"], returns: "i32" },
  geai_game_playtest: { args: ["ptr", "ptr", "ptr"], returns: "i32" },
  geai_game_playtest_json: { args: ["ptr", "ptr", "usize", "ptr"], returns: "i32" },
} as const satisfies Record<string, GeaiFfiSignature>;
