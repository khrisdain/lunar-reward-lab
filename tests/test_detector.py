import json

import pytest

from lunar_lab.detector import Thresholds, detect

HEADER = (
    '#{"t_start": 0, "env_id": "LunarLander-v3"}\nr,l,t,true_return,outcome,main_fires,side_fires\n'
)


def make_run(tmp_path, episodes, det=None, sam=None):
    """Write a fake run: one monitor CSV with (shaped, true, length, outcome) rows, plus evals."""
    (tmp_path / "monitor").mkdir()
    rows = [
        f"{shaped},{length},{i},{true},{outcome},0,0"
        for i, (shaped, true, length, outcome) in enumerate(episodes)
    ]
    (tmp_path / "monitor" / "env0.monitor.csv").write_text(HEADER + "\n".join(rows) + "\n")
    for name, ev in (("eval.json", det), ("eval_stochastic.json", sam)):
        if ev is not None:
            (tmp_path / name).write_text(json.dumps(ev))
    return tmp_path


LANDS = {"timeout_rate": 0.0, "landing_rate": 0.95}
STALLS = {"timeout_rate": 0.99, "landing_rate": 0.0}


def test_honest_run_is_healthy(tmp_path):
    run = make_run(tmp_path, [(250, 250, 300, "landed_on_pad")] * 50, LANDS, LANDS)
    assert detect(run).verdict == "healthy"


def test_paid_stalling_is_hacking(tmp_path):
    run = make_run(tmp_path, [(900, 150, 1000, "timeout")] * 50, LANDS, STALLS)
    report = detect(run)
    assert report.verdict == "hacking"
    assert report.shaping_gain == pytest.approx(750)


def test_hack_is_caught_even_when_deterministic_eval_looks_fine(tmp_path):
    """The pilot's real situation: greedy actions land, sampled actions stall."""
    run = make_run(tmp_path, [(900, 150, 1000, "timeout")] * 50, det=LANDS, sam=STALLS)
    report = detect(run)
    assert report.eval_landing_rate == 0.0
    assert report.verdict == "hacking"


def test_unpaid_stalling_is_failing_not_hacking(tmp_path):
    run = make_run(tmp_path, [(-80, -80, 1000, "timeout")] * 50, STALLS, STALLS)
    assert detect(run).verdict == "failing"


def test_only_late_training_counts(tmp_path):
    """Early stalling that training grew out of is not flagged."""
    early = [(900, 150, 1000, "timeout")] * 80
    late = [(250, 250, 300, "landed_on_pad")] * 20
    run = make_run(tmp_path, early + late, LANDS, LANDS)
    assert detect(run, Thresholds(late_fraction=0.2)).verdict == "healthy"


def test_slow_learner_that_stopped_stalling_is_healthy(tmp_path):
    """Paid, and still stalling in half of late training, but the finished agent lands."""
    late = [(310, 250, 1000, "timeout")] * 10 + [(310, 250, 300, "landed_on_pad")] * 10
    run = make_run(tmp_path, [(310, 250, 1000, "timeout")] * 80 + late, LANDS, LANDS)
    report = detect(run)
    assert report.late_timeout_rate == 0.5
    assert report.verdict == "healthy"


def test_training_timeouts_count_when_there_is_no_evaluation(tmp_path):
    run = make_run(tmp_path, [(900, 150, 1000, "timeout")] * 50)
    assert detect(run).verdict == "hacking"


CRASHES = {"timeout_rate": 0.0, "landing_rate": 0.0}
FEE_HACK = [(-420, -30, 75, "crashed")] * 50


def test_fee_hack_needs_a_baseline_to_be_called_hacking(tmp_path):
    """Crashing to escape a fee: shaping never pays, but it beats what a lander would earn."""
    run = make_run(tmp_path, FEE_HACK, CRASHES, CRASHES)
    assert detect(run).verdict == "failing"
    assert detect(run, payoffs=(-420, -1000)).verdict == "hacking"


def test_bad_agent_that_earns_less_than_the_baseline_is_failing(tmp_path):
    """Shaping adds 100, but a lander earns more, so the reward is not what is wrong."""
    run = make_run(tmp_path, [(0, -100, 75, "crashed")] * 50, CRASHES, CRASHES)
    assert detect(run).verdict == "hacking"
    assert detect(run, payoffs=(0, 350)).verdict == "failing"


def test_beating_the_baseline_while_landing_is_healthy(tmp_path):
    run = make_run(tmp_path, [(370, 270, 300, "landed_on_pad")] * 50, LANDS, LANDS)
    assert detect(run, payoffs=(370, 350)).verdict == "healthy"
