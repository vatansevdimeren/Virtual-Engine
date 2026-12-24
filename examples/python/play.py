"""Lets a small agent play one of the games and prints what happened.

    python examples/python/play.py                                  the greedy agent, first game
    python examples/python/play.py games/hayalet_labirenti.json --agent random --episodes 3
    python examples/python/play.py games/altin_tepeler.json --picture end.ppm

random  holds random buttons.
greedy  tries every plan for a moment on a snapshot, goes back, and keeps the one that ended best. It knows
        nothing about the game but what observe() tells: variables, lives, and where things are.
"""

import argparse
import random
import sys
from pathlib import Path

import geai

GAMES = Path(__file__).resolve().parents[2] / "games"
STATUS = {geai.PLAYING: "still playing", geai.WON: "WON", geai.LOST: "lost"}

PLATFORMER_PLANS = [geai.RIGHT, geai.RIGHT | geai.JUMP, geai.LEFT, geai.LEFT | geai.JUMP, geai.JUMP, 0]
TOPDOWN_PLANS = [geai.RIGHT, geai.LEFT, geai.UP, geai.DOWN, geai.RIGHT | geai.UP, geai.RIGHT | geai.DOWN,
                 geai.LEFT | geai.UP, geai.LEFT | geai.DOWN, 0]


class RandomAgent:
    def __init__(self, seed):
        self.random = random.Random(seed)

    def choose(self, game):
        """Returns a button mask and for how many ticks to hold it."""
        return self.random.choice(PLATFORMER_PLANS + TOPDOWN_PLANS) | self.random.choice([0, geai.FIRE]), 15


class GreedyAgent:
    LOOK_AHEAD = 45  # Ticks to try each plan for
    KEEP = 12        # Ticks to follow the best one before thinking again

    def __init__(self, seed):
        self.random = random.Random(seed)
        self.visits = {}

    def choose(self, game):
        state = game.observe(max_things=1)
        # Places seen often lose their appeal, so that the agent does not walk up and down forever.
        place = self.place(game.info)
        self.visits[place] = self.visits.get(place, 0) + 1

        platformer = state["player"] is not None and state["player"]["controller"] == "platformer"
        game.save()
        best = None
        for buttons in PLATFORMER_PLANS if platformer else TOPDOWN_PLANS:
            game.step(buttons | geai.FIRE, self.LOOK_AHEAD)
            score = self.score(state, game) + self.random.random() * 0.1
            game.restore()
            if best is None or score > best[0]:
                best = (score, buttons)
        return best[1] | geai.FIRE, self.KEEP

    @staticmethod
    def place(info):
        return info.level, round(info.player_x / 2), round(info.player_y / 2)

    def score(self, before, game):
        info = game.info
        if info.status != geai.PLAYING:
            return 1e6 if info.status == geai.WON else -1e6
        after = game.observe(max_things=200)
        score = 1000.0 * (info.level - before["level"]["number"])
        score -= 500.0 * max(before["lives"] - info.lives, 0)
        score += 30.0 * sum(after["vars"][name] - value for name, value in before["vars"].items())
        score -= 2.0 * self.visits.get(self.place(info), 0)
        # Things to walk into are sensors that are not dangerous, and goals.
        wanted = [thing["distance"] for thing in after["things"]
                  if "distance" in thing and (thing["tag"] == "goal" or (thing["tag"] == "none" and
                                                                         thing["body"] == "sensor"))]
        return score - (min(wanted) if wanted else 0.0)


def play(game, agent, max_ticks):
    """One episode: reset, then observe, decide and act until the game ends. Returns the last info."""
    before = game.restart()
    level, lives = before.level, before.lives
    values = game.observe(max_things=1)["vars"]
    while game.info.status == geai.PLAYING and game.info.tick < max_ticks:
        buttons, ticks = agent.choose(game)
        info = game.step(buttons, ticks)
        seconds = info.tick / 60
        now = game.observe(max_things=1)["vars"]
        changes = [f"{name} {values[name]} -> {now[name]}" for name in now if now[name] != values[name]]
        if info.level != level:
            changes.append(f"level {level} -> {info.level}")
        if info.lives != lives:
            changes.append(f"lives {lives} -> {info.lives}")
        if changes:
            print(f"  {seconds:6.1f} s  at ({info.player_x:.1f}, {info.player_y:.1f})  " + ", ".join(changes))
        level, lives, values = info.level, info.lives, now
    return game.info


def main():
    parser = argparse.ArgumentParser(description="Lets a small agent play a game.")
    parser.add_argument("game", nargs="?", type=Path, default=GAMES / "altin_tepeler.json")
    parser.add_argument("--agent", choices=["greedy", "random"], default="greedy")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=120.0, help="time limit of an episode, in the game")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--picture", type=Path, help="save the last frame as a PPM file")
    args = parser.parse_args()
    # Consoles that cannot show a letter get a question mark instead of an error.
    sys.stdout.reconfigure(errors="replace")

    try:
        game = geai.Game.from_file(args.game)
    except geai.BlueprintError as error:
        for item in error.diagnostics["items"]:
            print(f"{item['severity']}: {item['path']}: {item['message']}", file=sys.stderr)
        return 1
    with game:
        for episode in range(args.episodes):
            print(f"Episode {episode + 1}: {args.game.name}, {args.agent} agent")
            agent = (GreedyAgent if args.agent == "greedy" else RandomAgent)(args.seed + episode)
            info = play(game, agent, int(args.seconds * 60))
            print(f"  {STATUS[info.status]} after {info.tick / 60:.1f} s, level {info.level}/{info.level_count}, "
                  f"lives {info.lives}, state {game.state_hash:016x}")
        if args.picture:
            width, height = 640, 360
            args.picture.write_bytes(f"P6\n{width} {height}\n255\n".encode() + game.render(width, height))
            print(f"Last frame: {args.picture}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
