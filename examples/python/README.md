# Playing games from Python

`geai.py` wraps the C API of the engine (`geai.dll`) with `ctypes`. It needs a 64-bit Python 3.8 or newer and nothing else. `play.py` uses it: a small agent plays one of the games in `games/`.

Build the engine first (see the main README; the option `GEAI_BUILD_SHARED` is on by default). The newest `geai.dll` below `build/` is found by itself; set `GEAI_LIBRARY` to the path of another one.

```powershell
python examples\python\play.py
python examples\python\play.py games\hayalet_labirenti.json --agent random --episodes 3
python examples\python\play.py games\tugla_kirmaca.json --picture end.ppm
```

The same arguments give the same result every time, up to the state hash in the last line.

## The loop of an agent

```python
import geai

with geai.Game.from_file("games/altin_tepeler.json", seed=7) as game:
    game.restart()                                      # reset
    while game.info.status == geai.PLAYING:
        state = game.observe(radius=12)                 # a dict; observe_text() for a language model
        game.step(geai.RIGHT | geai.JUMP, ticks=6)      # act; 60 ticks are one second
    print(game.info, game.variable("gold"))
```

- `game.info` has the numbers most agents need (player, lives, level, status) without any JSON.
- `game.render(width, height)` returns RGB bytes. Pass the same `bytearray` again to avoid a new one per frame.
- `game.save(slot)` and `game.restore(slot)` go back in time, e.g. to try several plans. `play.py` does that.
- Rewards are up to you: compare lives, level, `status` and variables before and after a step.
- `restart()` always repeats the same random numbers. Load the game with another `seed` for a variation.

## Making games

`geai.validate(blueprint)` checks a blueprint (JSON text or a `dict`) and returns what is wrong, with a path and a hint for each problem; `Game(...)` raises `BlueprintError` with the same `diagnostics`. `game.playtest()` lets the engine find out whether every level can be finished. `geai_studio schema` prints the blueprint format.

## A world without a game

```python
with geai.World(seed=1) as world:
    ball = world.spawn(0, 5, tag=geai.TAG_PLAYER)
    world.spawn(0, 0, half_w=10, tag=geai.TAG_WALL, static=True)
    world.add_impulse(ball, 0, -3)
    world.step(60)
    print(world.get(ball), world.raycast(0, 20, 0, -1))
```

Failed calls raise `geai.Error` with the result `code` of the C API. All functions, and what may be called from several threads, are described in `engine/include/geai/engine_api.h`.
