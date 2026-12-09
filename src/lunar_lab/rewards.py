"""Reward wrappers: one honest tweak, one that invites reward hacking, and its fix.

Each wrapper sits between the game and PPO. It takes the reward the layer below
produced, adds its own term, and passes the total up. The game's code is untouched.

All three express preferences about the same two things the built-in reward already
cares about: being upright and moving slowly. What differs is *how* they pay for it,
and that difference decides whether the agent lands or learns to stall.
"""

import math

import gymnasium as gym
import numpy as np

# Observation indices (see scripts/random_agent.py for the full table).
VX, VY, ANGLE = 2, 3, 4


def upright_and_slow(obs, max_angle: float = 0.4, max_speed: float = 0.5) -> float:
    """Score in [0, 1]: 1 when perfectly upright and still, 0 when tilted or fast.

    Both factors fall off linearly: tilt reaches 0 at `max_angle` radians, speed at
    `max_speed` (observation units; a gentle touchdown is around 0.1-0.3).
    """
    tilt_score = np.clip(1.0 - abs(float(obs[ANGLE])) / max_angle, 0.0, 1.0)
    speed = math.hypot(float(obs[VX]), float(obs[VY]))
    speed_score = np.clip(1.0 - speed / max_speed, 0.0, 1.0)
    return float(tilt_score * speed_score)


class TimePenalty(gym.Wrapper):
    """Charge a small fee every frame, so taking longer always costs something.

    The built-in reward has no time cost: a lander that dawdles but lands loses
    nothing but fuel. Over the 1,000-frame limit this fee adds up to at most
    `1000 * cost`, which is small next to the +100 landing bonus.
    """

    def __init__(self, env: gym.Env, cost: float = 0.05):
        super().__init__(env)
        self.cost = cost

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward - self.cost, terminated, truncated, info


class UprightBonus(gym.Wrapper):
    """THE HACK. Pay `bonus * upright_and_slow(state)` on every frame.

    It sounds reasonable ("reward the lander for being steady"), but it pays for
    *being* in a good state rather than for *getting* there. A lander sitting upright
    on the pad earns about +1 per frame, up to +1,000 before the time limit. Coming to
    rest ends the episode and stops the payments, so the best strategy is to never
    come to rest.

    What PPO actually found, in 9 of 10 seeds: land on the pad, then tap the side
    engines on ~40% of frames. The game only ends a landing once the lander's physics
    body stops moving and falls asleep; the taps keep it awake, at 0.03 fuel each,
    until the timeout. The tenth seed hovers in the air instead.
    """

    def __init__(self, env: gym.Env, bonus: float = 1.0):
        super().__init__(env)
        self.bonus = bonus

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward + self.bonus * upright_and_slow(obs), terminated, truncated, info


class PotentialShaping(gym.Wrapper):
    """THE FIX. Pay for *changes* in a potential, F = gamma * phi(s') - phi(s).

    phi(s) = scale * upright_and_slow(s): the same preference as `UprightBonus`.

    Over an episode the shaping terms telescope: the discounted sum of F is
    -phi(s_0) + gamma^T * phi(s_T), so no strategy can farm it. Ng, Harada & Russell
    (1999) prove that shaping of this form leaves the optimal policy unchanged.

    Staying in the good zone pays (gamma - 1) * phi per frame: a small fee, which is
    exactly the "pay for getting better, and charge for waiting" fix.

    Two details the guarantee depends on:
    - `gamma` must be the agent's own discount factor.
    - phi is taken as 0 for a terminal state (crash or rest), because no future
      follows it. A truncated state is not terminal (the lander could have kept
      flying), so it keeps its real potential.
    """

    def __init__(self, env: gym.Env, gamma: float, scale: float = 10.0):
        super().__init__(env)
        self.gamma = gamma
        self.scale = scale
        self._prev_potential = 0.0

    def potential(self, obs) -> float:
        return self.scale * upright_and_slow(obs)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_potential = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        next_potential = 0.0 if terminated else self.potential(obs)
        shaping = self.gamma * next_potential - self._prev_potential
        self._prev_potential = next_potential
        return obs, reward + shaping, terminated, truncated, info
