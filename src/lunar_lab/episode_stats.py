"""Record what really happened in an episode, independent of any reward shaping.

`EpisodeStats` wraps the raw game, so it sees the game's own reward before any of our
reward wrappers touch it. At the end of each episode it writes these keys into `info`:

    true_return   sum of the game's built-in reward (what "solved >= 200" refers to)
    outcome       how the episode ended (see `Outcome`)
    main_fires    frames the main engine fired
    side_fires    frames a side engine fired

The Monitor wrapper on the outside logs them next to the shaped return, so every
training run records both "what the agent was paid" and "what actually happened".
That pair is what the reward-hack detector compares.
"""

from enum import StrEnum

import gymnasium as gym

# Discrete actions in LunarLander-v3.
NOOP, FIRE_LEFT, FIRE_MAIN, FIRE_RIGHT = range(4)

# The pad sits between the two flags, at x in [-0.2, 0.2] in observation units.
PAD_HALF_WIDTH = 0.2

# On the last frame the game replaces the reward with +100 (came to rest) or -100 (crash).
REST_REWARD = 100.0

INFO_KEYS = ("true_return", "outcome", "main_fires", "side_fires")


class Outcome(StrEnum):
    LANDED_ON_PAD = "landed_on_pad"
    LANDED_OFF_PAD = "landed_off_pad"
    CRASHED = "crashed"
    OUT_OF_BOUNDS = "out_of_bounds"
    TIMEOUT = "timeout"  # hit the 1,000-step limit: the signature of hovering

    @property
    def is_landing(self) -> bool:
        return self in (Outcome.LANDED_ON_PAD, Outcome.LANDED_OFF_PAD)


def classify_outcome(
    final_obs, final_raw_reward: float, terminated: bool, truncated: bool
) -> Outcome:
    """Name how an episode ended, using the same rules the game uses to end it.

    The game ends an episode (terminated) when the lander crashes, leaves the screen
    (|x| >= 1), or comes to rest. Coming to rest pays exactly +100 on the final frame,
    and that rule wins if both happen at once, so the final reward tells them apart.
    """
    if terminated:
        if final_raw_reward == REST_REWARD:
            if abs(final_obs[0]) <= PAD_HALF_WIDTH:
                return Outcome.LANDED_ON_PAD
            return Outcome.LANDED_OFF_PAD
        if abs(final_obs[0]) >= 1.0:
            return Outcome.OUT_OF_BOUNDS
        return Outcome.CRASHED
    if truncated:
        return Outcome.TIMEOUT
    raise ValueError("classify_outcome called before the episode ended")


class EpisodeStats(gym.Wrapper):
    """Track the true return, fuel use and outcome of each episode (see module doc)."""

    def reset(self, **kwargs):
        self._true_return = 0.0
        self._main_fires = 0
        self._side_fires = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._true_return += float(reward)
        self._main_fires += int(action == FIRE_MAIN)
        self._side_fires += int(action in (FIRE_LEFT, FIRE_RIGHT))

        if terminated or truncated:
            info = dict(info)
            info["true_return"] = self._true_return
            info["outcome"] = str(classify_outcome(obs, float(reward), terminated, truncated))
            info["main_fires"] = self._main_fires
            info["side_fires"] = self._side_fires
        return obs, reward, terminated, truncated, info
