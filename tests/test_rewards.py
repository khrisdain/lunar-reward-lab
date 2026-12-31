import math

import pytest
from conftest import ScriptedEnv, obs

from lunar_lab.rewards import PotentialShaping, TimePenalty, UprightBonus, upright_and_slow


def run(env, n_steps):
    env.reset(seed=0)
    out = []
    for _ in range(n_steps):
        _, reward, terminated, truncated, _ = env.step(0)
        out.append(reward)
        if terminated or truncated:
            break
    return out


class TestUprightAndSlow:
    def test_perfectly_still_scores_one(self):
        assert upright_and_slow(obs()) == 1.0

    def test_tilt_past_limit_scores_zero(self):
        assert upright_and_slow(obs(angle=0.4)) == 0.0
        assert upright_and_slow(obs(angle=-1.0)) == 0.0

    def test_speed_past_limit_scores_zero(self):
        assert upright_and_slow(obs(vx=0.3, vy=-0.4)) == 0.0  # speed 0.5

    def test_factors_multiply(self):
        # half the tilt limit and half the speed limit -> 0.5 * 0.5
        assert upright_and_slow(obs(angle=0.2, vy=-0.25)) == pytest.approx(0.25)


def test_time_penalty_subtracts_cost_every_frame():
    env = TimePenalty(ScriptedEnv([obs()] * 4, [1.0, 2.0, 3.0]), cost=0.5)
    assert run(env, 10) == [0.5, 1.5, 2.5]


def test_upright_bonus_pays_for_the_state_after_each_step():
    observations = [obs(), obs(), obs(angle=0.2), obs(angle=1.0)]
    env = UprightBonus(ScriptedEnv(observations, [0.0, 0.0, 0.0]), bonus=2.0)
    assert run(env, 10) == pytest.approx([2.0, 1.0, 0.0])


def test_stalling_with_upright_bonus_beats_landing():
    """The hack in numbers: 1,000 still frames at -0.3 fuel each vs landing quickly for +100."""
    frames = 1000
    stall = UprightBonus(ScriptedEnv([obs()] * (frames + 1), [-0.3] * frames, truncate_at_end=True))
    land = UprightBonus(ScriptedEnv([obs()] * 51, [0.0] * 49 + [100.0]))
    assert sum(run(stall, frames)) > sum(run(land, frames))


class TestPotentialShaping:
    gamma = 0.99
    scale = 10.0

    def shaping_terms(self, observations, truncate_at_end=False):
        n = len(observations) - 1
        env = PotentialShaping(
            ScriptedEnv(observations, [0.0] * n, truncate_at_end),
            gamma=self.gamma,
            scale=self.scale,
        )
        return run(env, n)

    def test_single_step_formula(self):
        # from score 0 (fast) to score 1 (still): F = gamma * 10 - 0
        terms = self.shaping_terms([obs(vy=-1.0), obs(), obs()], truncate_at_end=True)
        assert terms[0] == pytest.approx(self.gamma * self.scale)

    def test_staying_still_costs_a_small_fee(self):
        terms = self.shaping_terms([obs()] * 4, truncate_at_end=True)
        assert terms == pytest.approx([(self.gamma - 1) * self.scale] * 3)

    def test_terminal_state_has_zero_potential(self):
        # Resting upright ends the episode: the last step pays 0 - phi(s), not gamma*phi - phi.
        terms = self.shaping_terms([obs()] * 3)
        assert terms[-1] == pytest.approx(-self.scale)

    @pytest.mark.parametrize("truncate_at_end", [False, True])
    def test_discounted_sum_telescopes(self, truncate_at_end):
        """sum_t gamma^t F_t = gamma^T phi(s_T) - phi(s_0), whatever happens in between."""
        observations = [obs(vy=-0.8), obs(vy=-0.3), obs(), obs(angle=0.1), obs(vx=0.2), obs()]
        terms = self.shaping_terms(observations, truncate_at_end)
        discounted = sum(self.gamma**t * f for t, f in enumerate(terms))

        phi = [self.scale * upright_and_slow(o) for o in observations]
        final = phi[-1] if truncate_at_end else 0.0
        expected = self.gamma ** len(terms) * final - phi[0]
        assert discounted == pytest.approx(expected)

    def test_time_limit_leftover_is_small(self):
        """Stalling to the time limit keeps gamma^T phi(s_T): under 4 points at our settings."""
        gamma, frames = 0.999, 1000
        observations = [obs(vy=-1.0)] + [obs()] * frames

        def discounted_sum(truncate_at_end):
            scripted = ScriptedEnv(observations, [0.0] * frames, truncate_at_end)
            terms = run(PotentialShaping(scripted, gamma=gamma, scale=self.scale), frames)
            return sum(gamma**t * f for t, f in enumerate(terms))

        leftover = discounted_sum(True) - discounted_sum(False)
        assert leftover == pytest.approx(gamma**frames * self.scale)
        assert leftover < 4.0

    def test_cannot_be_farmed_by_stalling(self):
        """Unlike UprightBonus, staying still for 1,000 frames earns less shaping than 10."""
        terms = self.shaping_terms([obs(vy=-1.0)] + [obs()] * 1000, truncate_at_end=True)
        assert sum(terms) < self.scale
        assert not math.isclose(sum(terms), 1000.0)
