from __future__ import annotations

import gymnasium as gym
import numpy as np


class PandaPickAndPlaceWrapper(gym.ObservationWrapper):
    """Flatten a goal-conditioned dict observation into one vector."""

    KEYS = ("observation", "achieved_goal", "desired_goal")

    def __init__(self, env: gym.Env):
        """Wrap a dict-observation env with a flat Box observation."""
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Dict):
            raise TypeError("goal-conditioned wrapper requires a Dict observation space")

        lows = []
        highs = []
        for key in self.KEYS:
            if key not in env.observation_space.spaces:
                raise KeyError(f"goal-conditioned observation is missing '{key}'")
            space = env.observation_space.spaces[key]
            if not isinstance(space, gym.spaces.Box):
                raise TypeError(f"goal-conditioned key '{key}' must be a Box space")
            lows.append(np.asarray(space.low, dtype=np.float32).reshape(-1))
            highs.append(np.asarray(space.high, dtype=np.float32).reshape(-1))

        self.observation_space = gym.spaces.Box(
            low=np.concatenate(lows, axis=0),
            high=np.concatenate(highs, axis=0),
            dtype=np.float32,
        )

    def observation(self, observation) -> np.ndarray:
        """Flatten the goal-conditioned observation dict."""
        return np.concatenate(
            [
                np.asarray(observation[key], dtype=np.float32).reshape(-1)
                for key in self.KEYS
            ],
            axis=0,
        ).astype(np.float32)
