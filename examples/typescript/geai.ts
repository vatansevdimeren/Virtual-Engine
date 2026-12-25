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

export interface GeaiModuleRunOptions {
  ticks?: number;
  frames?: number;
  debug?: boolean;
  shaderPath?: string;
  outPath: string;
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

function validateAgentArgs(args: readonly string[]): void {
  if (args.length === 0) {
    return;
  }
  const cmd = args[0];
  if (
    (cmd === "verify-conflicts" || cmd === "module-run" || cmd === "check-shader") &&
    args.length >= 2
  ) {
    const label =
      cmd === "verify-conflicts" ? "manifestDir" : cmd === "module-run" ? "dllPath" : "shaderPath";
    assertSafePositionalPath(args[1], label);
  }
  for (let i = 1; i < args.length; i++) {
    const flag = args[i];
    if ((flag === "--out" || flag === "--shader") && i + 1 < args.length) {
      assertSafePositionalPath(args[i + 1], flag === "--out" ? "outPath" : "shaderPath");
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

  verifyConflicts(manifestDir: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(manifestDir, "manifestDir");
    return this.runAgent(["verify-conflicts", manifestDir]);
  }

  moduleRun(dllPath: string, options: GeaiModuleRunOptions): Promise<GeaiAgentResult> {
    assertSafePositionalPath(dllPath, "dllPath");
    assertSafePositionalPath(options.outPath, "outPath");
    const args = ["module-run", dllPath];
    if (options.ticks !== undefined) {
      args.push("--ticks", String(options.ticks));
    }
    if (options.frames !== undefined) {
      args.push("--frames", String(options.frames));
    }
    if (options.debug) {
      args.push("--debug");
    }
    if (options.shaderPath !== undefined) {
      assertSafePositionalPath(options.shaderPath, "shaderPath");
      args.push("--shader", options.shaderPath);
    }
    args.push("--out", options.outPath);
    return this.runAgent(args);
  }

  render3dDemo(outPngPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(outPngPath, "outPath");
    return this.runAgent(["render-3d-demo", "--out", outPngPath]);
  }

  checkShader(hlslPath: string): Promise<GeaiAgentResult> {
    assertSafePositionalPath(hlslPath, "shaderPath");
    return this.runAgent(["check-shader", hlslPath]);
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
  // Error reporting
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
