"""Zero-dependency Gymnasium-style vectorized RL environment wrapper for GameEngineForAI.

Uses only the Python standard library and `geai.py`. Steps all environments in parallel
using the native multi-threaded `geai_game_step_batch()` C ABI (`geai.step_game_batch`).

Example:
    from geai_gym import GeaiVectorEnv
    import geai

    with GeaiVectorEnv(geai.blueprint_example(), num_envs=16, ticks_per_step=4) as env:
        obs, infos = env.reset(seed=42)
        for _ in range(100):
            actions = [geai.RIGHT | geai.JUMP] * env.num_envs
            obs, rewards, terminateds, truncateds, infos = env.step(actions)
"""

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import geai


BlueprintInput = Union[str, bytes, Path, Dict[str, Any]]
RewardFn = Callable[[geai.GameInfo, geai.GameInfo], float]


def _default_reward(prev_info: geai.GameInfo, curr_info: geai.GameInfo) -> float:
    if curr_info.status == geai.WON:
        return 1.0
    if curr_info.status == geai.LOST:
        return -1.0
    reward = 0.0
    if curr_info.level > prev_info.level:
        reward += 1.0
    if curr_info.lives_lost > prev_info.lives_lost:
        reward -= float(curr_info.lives_lost - prev_info.lives_lost) * 0.5
    return reward


def _info_to_obs(info: geai.GameInfo) -> Dict[str, Any]:
    return {
        "tick": int(info.tick),
        "status": int(info.status),
        "level": int(info.level),
        "level_count": int(info.level_count),
        "level_tick": int(info.level_tick),
        "lives": int(info.lives),
        "lives_lost": int(info.lives_lost),
        "entity_count": int(info.entity_count),
        "player_id": int(info.player_id),
        "player_x": float(info.player_x),
        "player_y": float(info.player_y),
        "player_vel_x": float(info.player_vel_x),
        "player_vel_y": float(info.player_vel_y),
        "player_half_w": float(info.player_half_w),
        "player_half_h": float(info.player_half_h),
        "player_health": int(info.player_health),
        "player_on_ground": bool(info.player_on_ground),
    }


def _copy_info(src: geai.GameInfo) -> geai.GameInfo:
    return geai.GameInfo.from_buffer_copy(src)


class GeaiVectorEnv:
    """Gymnasium-style vectorized environment backed by `geai_game_step_batch()`.

    Follows the 5-tuple Gymnasium `step()` API:
        obs, rewards, terminateds, truncateds, infos = env.step(actions)
    and the 2-tuple `reset()` API:
        obs, infos = env.reset(seed=...)
    """

    def __init__(
        self,
        blueprint: BlueprintInput,
        num_envs: int = 16,
        *,
        ticks_per_step: int = 4,
        max_episode_steps: Optional[int] = None,
        auto_reset: bool = True,
        base_seed: int = 1000,
        observe_json: bool = False,
        reward_fn: Optional[RewardFn] = None,
        dll_path: Optional[Union[str, os.PathLike]] = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if ticks_per_step < 1:
            raise ValueError(f"ticks_per_step must be >= 1, got {ticks_per_step}")
        if max_episode_steps is not None and max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1, got {max_episode_steps}")

        if dll_path is not None:
            geai.load(dll_path)

        if isinstance(blueprint, os.PathLike):
            blueprint = Path(blueprint).read_text(encoding="utf-8")
        elif isinstance(blueprint, str):
            stripped = blueprint.lstrip()
            if stripped and stripped[0] not in "{[":
                candidate = Path(blueprint)
                try:
                    if candidate.is_file():
                        blueprint = candidate.read_text(encoding="utf-8")
                except OSError:
                    pass

        self.blueprint = blueprint
        self.num_envs = int(num_envs)
        self.ticks_per_step = int(ticks_per_step)
        self.max_episode_steps = max_episode_steps
        self.auto_reset = bool(auto_reset)
        self.base_seed = int(base_seed)
        self.observe_json = bool(observe_json)
        self._reward_fn: RewardFn = reward_fn or _default_reward

        self._games: List[geai.Game] = [
            geai.Game(blueprint, seed=self.base_seed + i) for i in range(self.num_envs)
        ]
        self._episode_steps: List[int] = [0] * self.num_envs
        self._closed = False

    def _build_obs(self, game: geai.Game, info: geai.GameInfo) -> Dict[str, Any]:
        if self.observe_json:
            return game.observe()
        return _info_to_obs(info)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Resets all environments and returns `(observations, infos)`."""
        if self._closed:
            raise RuntimeError("GeaiVectorEnv is closed")

        if seed is not None:
            new_seed = int(seed)
            new_games: List[geai.Game] = []
            try:
                for i in range(self.num_envs):
                    new_games.append(geai.Game(self.blueprint, seed=new_seed + i))
            except Exception:
                for game in new_games:
                    game.close()
                raise
            for game in self._games:
                game.close()
            self._games = new_games
            self.base_seed = new_seed
        else:
            for game in self._games:
                game.restart()

        self._episode_steps = [0] * self.num_envs
        obs: List[Dict[str, Any]] = []
        infos: List[Dict[str, Any]] = []
        for i, game in enumerate(self._games):
            info = game._update()
            obs.append(self._build_obs(game, info))
            infos.append({
                "env_index": i,
                "tick": int(info.tick),
                "status": int(info.status),
                "level": int(info.level),
                "episode_step": 0,
            })
        return obs, infos

    def step(
        self,
        actions: Sequence[int],
    ) -> Tuple[
        List[Dict[str, Any]],
        List[float],
        List[bool],
        List[bool],
        List[Dict[str, Any]],
    ]:
        """Steps all environments in parallel via `geai_game_step_batch()`.

        Args:
            actions: Sequence of `num_envs` button bitmasks (e.g. `geai.RIGHT | geai.JUMP`).

        Returns:
            `(observations, rewards, terminateds, truncateds, infos)`
        """
        if self._closed:
            raise RuntimeError("GeaiVectorEnv is closed")
        if len(actions) != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} actions, got {len(actions)}"
            )

        prev_infos = [_copy_info(game.info) for game in self._games]
        btn_list = [int(a) for a in actions]

        geai.step_game_batch(self._games, buttons=btn_list, ticks=self.ticks_per_step)

        observations: List[Dict[str, Any]] = []
        rewards: List[float] = []
        terminateds: List[bool] = []
        truncateds: List[bool] = []
        infos: List[Dict[str, Any]] = []

        for i, game in enumerate(self._games):
            curr = game._update()
            self._episode_steps[i] += 1

            terminated = curr.status != geai.PLAYING
            truncated = (
                not terminated
                and self.max_episode_steps is not None
                and self._episode_steps[i] >= self.max_episode_steps
            )
            reward = float(self._reward_fn(prev_infos[i], curr))

            env_info: Dict[str, Any] = {
                "env_index": i,
                "tick": int(curr.tick),
                "status": int(curr.status),
                "level": int(curr.level),
                "episode_step": self._episode_steps[i],
            }

            if (terminated or truncated) and self.auto_reset:
                env_info["final_observation"] = self._build_obs(game, curr)
                env_info["final_status"] = int(curr.status)
                curr = game.restart()
                self._episode_steps[i] = 0

            observations.append(self._build_obs(game, curr))
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(env_info)

        return observations, rewards, terminateds, truncateds, infos

    def close(self) -> None:
        """Closes all underlying `geai.Game` handles."""
        if self._closed:
            return
        self._closed = True
        for game in self._games:
            game.close()
        self._games.clear()

    def __enter__(self) -> "GeaiVectorEnv":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            self.close()
