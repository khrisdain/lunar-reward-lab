"""Run the watch script without a window, on an untrained agent saved to a temp folder."""

import pytest
import watch_agent
from stable_baselines3 import PPO

from lunar_lab.envs import make_env


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    env = make_env("baseline")
    PPO("MlpPolicy", env, seed=0, device="cpu").save(runs / "baseline" / "seed0" / "model.zip")
    env.close()
    return runs


def watch(monkeypatch, capsys, runs, *args):
    argv = ["watch_agent.py", "--runs", str(runs), "--no-render", *args]
    monkeypatch.setattr("sys.argv", argv)
    watch_agent.main()
    return capsys.readouterr().out.splitlines()


def test_prints_one_line_per_episode(monkeypatch, capsys, runs_dir):
    header, *episodes = watch(monkeypatch, capsys, runs_dir, "baseline", "--episodes", "2")
    assert "sampled actions" in header
    assert [line.split(":")[0] for line in episodes] == ["Episode 1", "Episode 2"]


def test_sampled_episodes_are_repeatable(monkeypatch, capsys, runs_dir):
    first = watch(monkeypatch, capsys, runs_dir, "--episodes", "2")
    second = watch(monkeypatch, capsys, runs_dir, "--episodes", "2")
    assert first == second


def test_greedy_flag_changes_the_actions(monkeypatch, capsys, runs_dir):
    sampled = watch(monkeypatch, capsys, runs_dir, "--episodes", "1")
    greedy = watch(monkeypatch, capsys, runs_dir, "--episodes", "1", "--greedy")
    assert "greedy actions" in greedy[0]
    assert sampled[1] != greedy[1]


def test_missing_model_says_how_to_train_it(monkeypatch, capsys, runs_dir):
    with pytest.raises(SystemExit):
        watch(monkeypatch, capsys, runs_dir, "potential", "--seed", "3")
    assert "lunar_lab.train --variant potential --seed 3" in capsys.readouterr().err
