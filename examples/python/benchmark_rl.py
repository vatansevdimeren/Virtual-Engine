"""Parallel RL throughput benchmark and determinism verifier for GameEngineForAI.

Spawns parallel GeaiGame instances via geai.dll, benchmarks both the single-env
Python `game.step()` loop and the native multi-threaded `geai_game_step_batch()`
call (`geai.step_game_batch`), prints aggregate steps/sec and simulated-time
speedup, and verifies bit-exact deterministic state hashes across both paths.

Usage:
    python examples/python/benchmark_rl.py
    python examples/python/benchmark_rl.py --envs 64 --steps 500 --ticks-per-step 4
    python examples/python/benchmark_rl.py --blueprint games/golden_hills.json
"""

import argparse
import sys
import time
from pathlib import Path

# Allow running directly from repo root or examples/python/
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geai


ACTIONS = (
    0,
    geai.LEFT,
    geai.RIGHT,
    geai.JUMP,
    geai.RIGHT | geai.JUMP,
    geai.LEFT | geai.JUMP,
    geai.FIRE,
    geai.RIGHT | geai.FIRE,
)


def run_rollout(blueprint, num_envs, num_steps, ticks_per_step):
    """Spawns `num_envs` GeaiGame instances, runs `num_steps` RL steps via single-env `game.step()`."""
    games = [geai.Game(blueprint, seed=1000 + env_idx) for env_idx in range(num_envs)]
    total_ticks = 0
    episodes_finished = 0
    try:
        t0 = time.perf_counter()
        for step_idx in range(num_steps):
            base = step_idx * 131
            for env_idx, game in enumerate(games):
                action = ACTIONS[(base + env_idx * 17) & 7]
                info = game.step(buttons=action, ticks=ticks_per_step)
                total_ticks += ticks_per_step
                if info.status != geai.PLAYING:
                    episodes_finished += 1
                    game.restart()
        elapsed = time.perf_counter() - t0
        hashes = [game.state_hash for game in games]
    finally:
        for game in games:
            game.close()
    return elapsed, total_ticks, episodes_finished, hashes


def run_rollout_batch(blueprint, num_envs, num_steps, ticks_per_step):
    """Spawns `num_envs` GeaiGame instances, runs `num_steps` RL steps via native `geai_game_step_batch()`."""
    games = [geai.Game(blueprint, seed=1000 + env_idx) for env_idx in range(num_envs)]
    total_ticks = 0
    episodes_finished = 0
    try:
        t0 = time.perf_counter()
        for step_idx in range(num_steps):
            base = step_idx * 131
            buttons = [ACTIONS[(base + env_idx * 17) & 7] for env_idx in range(num_envs)]
            geai.step_game_batch(games, buttons=buttons, ticks=ticks_per_step)
            total_ticks += ticks_per_step * num_envs
            for game in games:
                info = game._update()
                if info.status != geai.PLAYING:
                    episodes_finished += 1
                    game.restart()
        elapsed = time.perf_counter() - t0
        hashes = [game.state_hash for game in games]
    finally:
        for game in games:
            game.close()
    return elapsed, total_ticks, episodes_finished, hashes


def _print_stats(label, elapsed, total_rl_steps, total_ticks, episodes):
    steps_per_sec = total_rl_steps / max(elapsed, 1e-9)
    ticks_per_sec = total_ticks / max(elapsed, 1e-9)
    sim_seconds = total_ticks / 60.0
    realtime_x = sim_seconds / max(elapsed, 1e-9)
    print(f"[{label}]")
    print(f"  Elapsed:            {elapsed:.4f} s")
    print(f"  Total RL steps:     {total_rl_steps:,} ({steps_per_sec:,.1f} steps/sec)")
    print(f"  Total engine ticks: {total_ticks:,} ({ticks_per_sec:,.1f} ticks/sec, {realtime_x:,.1f}x realtime)")
    print(f"  Episodes completed: {episodes:,}")


def main():
    parser = argparse.ArgumentParser(description="GameEngineForAI parallel RL benchmark")
    parser.add_argument("--envs", type=int, default=64, help="Number of parallel GeaiGame instances (default: 64)")
    parser.add_argument("--steps", type=int, default=500, help="RL steps per environment (default: 500)")
    parser.add_argument("--ticks-per-step", type=int, default=4, help="Engine ticks per RL step (default: 4)")
    parser.add_argument("--blueprint", type=str, default=None, help="Optional blueprint JSON file path")
    args = parser.parse_args()

    if args.blueprint:
        blueprint = Path(args.blueprint).read_text(encoding="utf-8")
        source = args.blueprint
    else:
        blueprint = geai.blueprint_example()
        source = "<geai_blueprint_example>"

    total_rl_steps = args.envs * args.steps
    print(f"Benchmark: {args.envs} parallel GeaiGame instances | {args.steps} RL steps x {args.ticks_per_step} ticks")
    print(f"Blueprint: {source}")

    # Pass 1: single-env game.step() loop
    elapsed_seq, total_ticks_seq, episodes_seq, hashes_seq = run_rollout(
        blueprint, args.envs, args.steps, args.ticks_per_step
    )
    _print_stats("single-env game.step()", elapsed_seq, total_rl_steps, total_ticks_seq, episodes_seq)

    # Pass 2: native multi-threaded geai_game_step_batch()
    elapsed_bat, total_ticks_bat, episodes_bat, hashes_bat = run_rollout_batch(
        blueprint, args.envs, args.steps, args.ticks_per_step
    )
    _print_stats("batch geai_game_step_batch()", elapsed_bat, total_rl_steps, total_ticks_bat, episodes_bat)

    speedup = elapsed_seq / max(elapsed_bat, 1e-9)
    print(f"Batch speedup vs single-env: {speedup:.2f}x")

    # Pass 3: deterministic hash verification (single-env replay + batch vs single-env)
    _, _, _, hashes_replay = run_rollout(
        blueprint, args.envs, args.steps, args.ticks_per_step
    )
    mismatches_replay = sum(1 for a, b in zip(hashes_seq, hashes_replay) if a != b)
    mismatches_batch = sum(1 for a, b in zip(hashes_seq, hashes_bat) if a != b)
    if mismatches_replay != 0 or mismatches_batch != 0 or any(h == 0 for h in hashes_seq):
        print(
            f"[FAIL] Determinism check failed "
            f"(replay mismatches={mismatches_replay}, batch mismatches={mismatches_batch} out of {args.envs})",
            file=sys.stderr,
        )
        return 1

    combined = 0
    for h in hashes_seq:
        combined ^= h
    print(f"[PASS] Determinism verified across all {args.envs} envs (single-env == batch, XOR hash: 0x{combined:016x})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
