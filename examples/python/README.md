# Playing & Building Games from Python (Virtual Engine v11.0.0)

`geai.py` provides zero-dependency Python 3.8+ bindings for GameEngineForAI (`Virtual Engine v11.0.0`, gameplay module **ABI v5.6**, pure C11 runtime `engine_api.h`, **32 `geai_agent` commands**):

- **`World` & `Game`**: `ctypes` wrappers around `geai.dll` (`engine/include/geai/engine_api.h`), including batched multi-threaded stepping (`step_world_batch`, `step_game_batch`).
- **`AgentClient`**: Zero-dependency subprocess wrapper for the 32 `geai_agent` CLI commands (`capabilities`, `new-game`, `build-game`, `scaffold`, `style-init`, `asset-gen`, `asset-gen-3d`, `asset-cook`, `asset-cook-3d`, `sfx-gen`, `verify-conflicts`, `module-run`, `qa-gate`, `playtest-bot`, `package`, etc.).
- **`DaemonClient`**: Persistent newline-delimited JSON-RPC client for `geai_agent daemon` (`ping`, `exec`, `session_open`, `session_step`, `session_inspect`, `session_screenshot`, `session_snapshot_save`, `session_snapshot_restore`, `session_close`, `quit`) with zero cold-start overhead.
- **`geai_gym.py` (`GeaiVectorEnv`)**: Gymnasium-style vectorized RL environment backed by `geai_game_step_batch()`.

Build the engine first (see the main README; `GEAI_BUILD_SHARED` is on by default). The newest `geai.dll` / `geai_agent.exe` below `build/` is discovered automatically; override with `GEAI_LIBRARY` or `GEAI_AGENT`.

```powershell
python examples\python\play.py
python examples\python\play.py games\ghost_maze.json --agent random --episodes 3
python examples\python\play.py games\brick_breaker.json --picture end.ppm
```

## Blueprint Loop (`geai.Game`)

```python
import geai

with geai.Game.from_file("games/golden_hills.json", seed=7) as game:
    game.restart()
    while game.info.status == geai.PLAYING:
        state = game.observe(radius=12)
        game.step(geai.RIGHT | geai.JUMP, ticks=6)  # 60 ticks = 1 second
    print(game.info, game.variable("gold"))
```

- `game.info` exposes player position, lives, level, and status without JSON parsing.
- `game.render(width, height)` returns RGB bytes (reuse a `bytearray` to avoid allocations).
- `game.save(slot)` and `game.restore(slot)` enable instant deterministic rollback.
- `geai.validate(blueprint)` checks a blueprint and returns structured diagnostics; `game.playtest()` runs automated reachability playtesting.

## CLI Workflow (`AgentClient` — 32 Commands)

```python
from geai import AgentClient

agent = AgentClient()
caps = agent.capabilities()
agent.new_game("games/my_arena", name="my_arena", template="topdown", style="tactical_clean")
agent.scaffold("games/my_arena", "hazards", phase="simulation", owner="agent-hazards", is_3d=False)
agent.style_init("games/my_arena/style.json", preset="cyberpunk")
agent.asset_gen("games/my_arena/hero.png", kind="hd_hero", size=128)
agent.asset_cook("raw_hero.png", "games/my_arena/hero_cooked.png", width=128, height=128)
agent.verify_conflicts("games/my_arena/manifests", check_files=True)
agent.build_game("games/my_arena", config="Release")
bot = agent.playtest_bot("build/release/apex_horizon.dll", persona="combat", ticks=90, visual_audit=True)
agent.package("build/release/apex_horizon.dll", "dist/apex_horizon", name="apex_horizon")
```

## Persistent Stateful Sessions (`DaemonClient`)

```python
from geai import DaemonClient

with DaemonClient() as daemon:
    print(daemon.ping())
    daemon.session_open("build/release/apex_horizon.dll", width=640, height=360)
    daemon.session_step(ticks=30, buttons=4)  # UP
    info = daemon.session_inspect()
    daemon.session_screenshot("frame.png", debug=True)
    daemon.session_snapshot_save()
    daemon.session_step(ticks=60)
    daemon.session_snapshot_restore()
    daemon.session_close()
    daemon.quit()
```

## Vectorized RL (`geai_gym.GeaiVectorEnv`)

```python
import geai
from geai_gym import GeaiVectorEnv

with GeaiVectorEnv(geai.blueprint_example(), num_envs=16, ticks_per_step=4) as env:
    obs, infos = env.reset(seed=42)
    for _ in range(100):
        actions = [geai.RIGHT | geai.JUMP] * env.num_envs
        obs, rewards, terminateds, truncateds, infos = env.step(actions)
```

## Standalone Physics World (`geai.World`)

```python
with geai.World(seed=1) as world:
    ball = world.spawn(0, 5, tag=geai.TAG_PLAYER)
    world.spawn(0, 0, half_w=10, tag=geai.TAG_WALL, static=True)
    world.add_impulse(ball, 0, -3)
    world.step(60)
    print(world.get(ball), world.raycast(0, 20, 0, -1))
```

Failed calls raise `geai.Error` with the C API result `code`. See `engine/include/geai/engine_api.h` for the full native contract.
