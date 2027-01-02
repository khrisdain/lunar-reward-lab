"""What an agent earns on a given reward rule, next to what it earns on the real game.

Training logs say what an agent was paid, but not what a good agent would have been paid
under the same rule. To find that out, the good agent has to play under it.
"""

from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from lunar_lab.envs import make_env


def play(
    model_path: Path, variant: str, episodes: int = 50, episode_seed: int = 50_000
) -> tuple[float, float]:
    """Mean (modified, true) return under `variant`'s reward, with sampled actions.

    The same `episode_seed` gives every agent the same terrains, so results are paired.
    """
    torch.set_num_threads(1)
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(episode_seed)
    env = make_env(variant)
    modified, true = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=episode_seed + i)
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total += float(reward)
            done = terminated or truncated
        modified.append(total)
        true.append(info["true_return"])
    env.close()
    return float(np.mean(modified)), float(np.mean(true))
