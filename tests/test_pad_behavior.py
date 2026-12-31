import math

import numpy as np
import pytest
from conftest import obs
from stable_baselines3 import PPO

from lunar_lab.envs import make_env
from lunar_lab.pad_behavior import measure, summarize_ground

# Action order: do nothing, left engine, main engine, right engine.


def test_only_frames_with_a_leg_down_count():
    observations = np.array([obs(), obs(left=1.0), obs(right=1.0), obs()])
    probs = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],  # in the air: ignored
            [0.6, 0.1, 0.0, 0.3],
            [0.2, 0.5, 0.2, 0.1],
            [0.0, 0.0, 1.0, 0.0],  # in the air: ignored
        ]
    )
    stats = summarize_ground(observations, probs)
    assert stats == pytest.approx(
        {
            "ground_frames": 0.5,
            "p_noop": 0.4,
            "p_main": 0.1,
            "p_side": 0.5,
            "noop_favorite": 0.5,
        }
    )


def test_agent_that_never_lands_has_no_ground_numbers():
    stats = summarize_ground(np.array([obs(), obs()]), np.full((2, 4), 0.25))
    assert stats["ground_frames"] == 0.0
    assert math.isnan(stats["p_noop"])


def test_measure_is_repeatable():
    env = make_env("baseline")
    model = PPO("MlpPolicy", env, seed=0, device="cpu")
    first, second = measure(model, n_episodes=3), measure(model, n_episodes=3)
    env.close()
    assert first == pytest.approx(second, nan_ok=True)
