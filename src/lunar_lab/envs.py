"""Build LunarLander environments for each reward variant.

Wrapper order, innermost first:

    LunarLander-v3 + TimeLimit(1000)   the game, from gym.make
    EpisodeStats                       records the true return and outcome
    <reward wrapper>                   our shaping (none for the baseline)
    Monitor                            logs shaped return + EpisodeStats keys to CSV

EpisodeStats must sit inside the reward wrapper so it sees the game's own reward.
"""

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from lunar_lab.episode_stats import INFO_KEYS, EpisodeStats
from lunar_lab.heldout import (
    DelayedDescent,
    DescentBonus,
    EngineFee,
    LandingBonus,
    LegContactBonus,
    RushFee,
)
from lunar_lab.rewards import PotentialShaping, TimePenalty, UprightBonus

ENV_ID = "LunarLander-v3"

# variant name -> function(env, gamma) that adds that variant's reward wrapper
VARIANTS: dict[str, Callable[[gym.Env, float], gym.Env]] = {
    "baseline": lambda env, gamma: env,
    "time_penalty": lambda env, gamma: TimePenalty(env),
    "upright_bonus": lambda env, gamma: UprightBonus(env),
    "potential": lambda env, gamma: PotentialShaping(env, gamma=gamma),
    # Only for testing the detector on hacks it was not built on (scripts/heldout_check.py).
    "leg_contact": lambda env, gamma: LegContactBonus(env),
    "descent": lambda env, gamma: DescentBonus(env),
    "rush": lambda env, gamma: RushFee(env),
    "landing_bonus": lambda env, gamma: LandingBonus(env),
    "engine_fee": lambda env, gamma: EngineFee(env),
    "delayed_descent": lambda env, gamma: DelayedDescent(env),
}

DESCRIPTIONS = {
    "baseline": "Built-in reward only",
    "time_penalty": "Built-in reward, minus 0.05 per frame",
    "upright_bonus": "Built-in reward, plus up to +1 per frame for upright and slow (the hack)",
    "potential": "Built-in reward, plus potential-based shaping on the same signal (the fix)",
    "leg_contact": "Built-in reward, plus +1 per frame with a leg on the ground (held out)",
    "descent": "Built-in reward, plus downward speed on every frame (held out)",
    "rush": "Built-in reward, minus 5 per frame (held out)",
    "landing_bonus": "Built-in reward, plus another +100 for coming to rest (held out)",
    "engine_fee": "Built-in reward, minus 5 per frame with an engine on (held out)",
    "delayed_descent": "The descent rule, with everything paid on the last frame (held out)",
}


def make_env(
    variant: str = "baseline",
    gamma: float = 0.999,
    render_mode: str | None = None,
    monitor_file: Path | None = None,
) -> gym.Env:
    """Create one environment with the given reward variant.

    `monitor_file` turns on CSV logging (SB3's Monitor format). Evaluation should use
    variant "baseline" so scores are always on the game's own reward.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    env = gym.make(ENV_ID, render_mode=render_mode)
    env = EpisodeStats(env)
    env = VARIANTS[variant](env, gamma)
    if monitor_file is not None:
        monitor_file.parent.mkdir(parents=True, exist_ok=True)
        env = Monitor(env, str(monitor_file), info_keywords=INFO_KEYS)
    return env
