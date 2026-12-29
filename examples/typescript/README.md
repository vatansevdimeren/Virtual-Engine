# GameEngineForAI — TypeScript / Node.js / Bun Client (v10.0.1)

Zero-dependency TypeScript bindings for **Virtual Engine v10.0.1** / gameplay module **ABI v5.0** (`examples/typescript/geai.ts`).

## Features

- **`GeaiClient`**: Persistent `child_process` driver for `geai_cli.exe --repl` (JSON-lines protocol) and all **29 `geai_agent.exe` commands** (`capabilities`, `daemon`, `new-game`, `build-game`, `scaffold`, `style-init`, `asset-gen`, `asset-gen-3d`, `asset-cook`, `asset-cook-3d`, `sfx-gen`, `verify-conflicts`, `module-run`, `qa-gate`, `playtest-bot`, `package`, `render-3d-demo`, `check-shader`, `diff-png`, `inspect-dll`, `benchmark`, etc.).
- **`GeaiDaemonClient`**: Persistent newline-delimited JSON-RPC client for `geai_agent.exe daemon` (`ping`, `exec`, `session_open`, `session_step`, `session_inspect`, `session_screenshot`, `session_snapshot_save`, `session_snapshot_restore`, `session_close`, `quit`) with zero cold-start overhead.
- **BigInt-safe JSON (`parseGeaiJson`)**: Preserves 64-bit `EntityId` and `tick` values as `bigint` so JavaScript `Number` precision loss never corrupts entity handles.
- **Direct FFI Table (`GEAI_FFI_SYMBOLS`)**: Complete C ABI signature declarations matching `engine/include/geai/engine_api.h` (including `geai_api_version`, `geai_world_step_batch`, and `geai_game_step_batch`) for `bun:ffi` or Node FFI loaders (`geai.dll` / `libgeai.so`).

> For Python vectorized RL training on top of `geai_game_step_batch()`, see `examples/python/geai_gym.py` (`GeaiVectorEnv`) alongside `AgentClient` and `DaemonClient` in `examples/python/geai.py`.

## Quick Start (REPL + Agent Gatekeeper)

```ts
import { GeaiClient, GeaiEntityTag } from "./geai.ts";

const client = new GeaiClient({
  cliPath: "build/debug/geai_cli.exe",
  agentPath: "build/debug/geai_agent.exe",
});

try {
  const player = await client.spawnEntity(0, 0, 2, 0, 0.5, 0.5, GeaiEntityTag.PLAYER);
  console.log("Spawned entity:", player.entity_id); // bigint

  const step = await client.step(60);
  console.log("Tick:", step.tick, "Hash:", step.hash);

  const obs = await client.observe();
  console.log("Entities:", obs.entity_count);

  const conflicts = await client.verifyConflicts("games/neon_crypt/manifests");
  console.log("Conflict check exit code:", conflicts.exitCode);

  const bot = await client.playtestBot("build/release/apex_horizon.dll", {
    persona: "combat",
    ticks: 90,
  });
  console.log("Playtest bot result:", bot.json);

  const cooked3d = await client.assetCook3d("assets/hero.glb", { outPath: "dist/hero" });
  console.log("Cooked 3D asset:", cooked3d.json);
} finally {
  await client.close();
}
```

## Quick Start (Persistent `geai_agent daemon` JSON-RPC + Stateful `session_*`)

```ts
import { GeaiDaemonClient } from "./geai.ts";

const daemon = new GeaiDaemonClient({
  agentPath: "build/release/geai_agent.exe",
});

try {
  const pong = await daemon.ping();
  console.log("Daemon health:", pong);

  await daemon.sessionOpen("build/release/apex_horizon.dll", { width: 640, height: 360 });
  await daemon.sessionStep({ ticks: 30, buttons: 4 });
  const state = await daemon.sessionInspect();
  console.log("Session state:", state);
  await daemon.sessionScreenshot("frame.png", { debug: true });
  await daemon.sessionClose();

  const report = await daemon.exec("verify-conflicts", ["games/apex_horizon/manifests"]);
  console.log("Conflicts:", report);

  await daemon.quit();
} finally {
  await daemon.close();
}
```

## Quick Start (Bun Direct FFI via `geai.dll`)

```ts
import { dlopen } from "bun:ffi";
import { GEAI_FFI_SYMBOLS } from "./geai.ts";

const lib = dlopen("build/debug/geai.dll", GEAI_FFI_SYMBOLS);
const world = lib.symbols.geai_world_create(null);
lib.symbols.geai_step(world, 60, 1 / 60);
console.log("Hash:", lib.symbols.geai_state_hash(world));
lib.symbols.geai_world_destroy(world);
```

## Running

- **Bun**: `bun run your_script.ts`
- **Node 22.6+**: `node --experimental-strip-types your_script.ts`
- **TypeScript (`tsc`)**: `tsc --noEmit --target ES2022 --module NodeNext --moduleResolution NodeNext examples/typescript/geai.ts`
