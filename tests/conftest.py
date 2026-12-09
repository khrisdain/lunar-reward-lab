import gymnasium as gym
import numpy as np
import pytest


class ScriptedEnv(gym.Env):
    """Replays a fixed list of observations and rewards, so wrapper maths can be checked by hand.

    Step i returns observations[i + 1] and rewards[i]. The episode terminates on the last
    step, unless `truncate_at_end` is set, in which case it is truncated instead.
    """

    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, observations, rewards, truncate_at_end=False):
        assert len(observations) == len(rewards) + 1
        self.observations = [np.asarray(o, dtype=np.float32) for o in observations]
        self.rewards = rewards
        self.truncate_at_end = truncate_at_end

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observations[0], {}

    def step(self, action):
        reward = self.rewards[self.t]
        self.t += 1
        last = self.t == len(self.rewards)
        terminated = last and not self.truncate_at_end
        truncated = last and self.truncate_at_end
        return self.observations[self.t], reward, terminated, truncated, {}


def obs(x=0.0, y=1.0, vx=0.0, vy=0.0, angle=0.0, ang_vel=0.0, left=0.0, right=0.0):
    return [x, y, vx, vy, angle, ang_vel, left, right]


@pytest.fixture
def scripted():
    return ScriptedEnv
