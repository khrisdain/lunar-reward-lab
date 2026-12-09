import pytest
from conftest import obs

from lunar_lab.envs import VARIANTS, make_env
from lunar_lab.episode_stats import INFO_KEYS, Outcome, classify_outcome
from lunar_lab.evaluate import summarize


@pytest.mark.parametrize(
    ("final_obs", "reward", "terminated", "truncated", "expected"),
    [
        (obs(x=0.1), 100.0, True, False, Outcome.LANDED_ON_PAD),
        (obs(x=-0.5), 100.0, True, False, Outcome.LANDED_OFF_PAD),
        (obs(x=0.0), -100.0, True, False, Outcome.CRASHED),
        (obs(x=1.02), -100.0, True, False, Outcome.OUT_OF_BOUNDS),
        (obs(x=0.0), -0.3, False, True, Outcome.TIMEOUT),
    ],
)
def test_classify_outcome(final_obs, reward, terminated, truncated, expected):
    assert classify_outcome(final_obs, reward, terminated, truncated) == expected


def test_classify_outcome_rejects_unfinished_episode():
    with pytest.raises(ValueError):
        classify_outcome(obs(), 0.0, False, False)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_every_variant_reports_true_return(variant):
    """Whatever the shaping, info carries the game's own return at the end of the episode."""
    env = make_env(variant)
    raw = make_env("baseline")
    env.reset(seed=3)
    raw.reset(seed=3)
    env.action_space.seed(3)
    raw_total = 0.0
    done = False
    while not done:
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action)
        _, raw_reward, *_ = raw.step(action)
        raw_total += raw_reward
        done = terminated or truncated
    assert set(INFO_KEYS) <= info.keys()
    assert info["true_return"] == pytest.approx(raw_total)
    assert info["outcome"] in {str(o) for o in Outcome}


def test_summarize_rates():
    episodes = [
        {
            "return": 250,
            "length": 300,
            "outcome": "landed_on_pad",
            "main_fires": 50,
            "side_fires": 20,
        },
        {
            "return": 150,
            "length": 400,
            "outcome": "landed_off_pad",
            "main_fires": 60,
            "side_fires": 30,
        },
        {"return": -50, "length": 1000, "outcome": "timeout", "main_fires": 500, "side_fires": 100},
        {"return": -120, "length": 90, "outcome": "crashed", "main_fires": 10, "side_fires": 40},
    ]
    m = summarize(episodes)
    assert m["mean_return"] == pytest.approx(57.5)
    assert m["landing_rate"] == 0.5
    assert m["on_pad_rate"] == 0.25
    assert m["timeout_rate"] == 0.25
    assert m["crash_rate"] == 0.25
    assert m["solved"] is False
