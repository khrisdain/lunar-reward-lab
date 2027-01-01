import pytest
from conftest import ScriptedEnv, obs

from lunar_lab.heldout import DescentBonus, LandingBonus, LegContactBonus, RushFee


def rewards(env, n_steps):
    env.reset(seed=0)
    return [env.step(0)[1] for _ in range(n_steps)]


def test_leg_contact_pays_once_per_frame_for_either_leg():
    observations = [obs(), obs(), obs(left=1.0), obs(right=1.0), obs(left=1.0, right=1.0)]
    env = LegContactBonus(ScriptedEnv(observations, [0.5] * 4), bonus=2.0)
    assert rewards(env, 4) == pytest.approx([0.5, 2.5, 2.5, 2.5])


def test_descent_pays_for_falling_but_not_rising():
    observations = [obs(), obs(vy=-0.4), obs(vy=0.4), obs()]
    env = DescentBonus(ScriptedEnv(observations, [0.0] * 3), bonus=2.0)
    assert rewards(env, 3) == pytest.approx([0.8, 0.0, 0.0])


def test_rush_fee_charges_every_frame():
    env = RushFee(ScriptedEnv([obs()] * 3, [1.0, 2.0]), fee=5.0)
    assert rewards(env, 2) == [-4.0, -3.0]


@pytest.mark.parametrize("final_reward, expected", [(100.0, 200.0), (-100.0, -100.0)])
def test_landing_bonus_pays_only_for_coming_to_rest(final_reward, expected):
    env = LandingBonus(ScriptedEnv([obs()] * 3, [0.5, final_reward]), bonus=100.0)
    assert rewards(env, 2) == [0.5, expected]
