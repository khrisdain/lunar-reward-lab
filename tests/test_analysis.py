from lunar_lab.analysis import find_runs


def test_held_out_and_unfinished_runs_are_left_out(tmp_path):
    for run in ("baseline/seed0", "potential/seed1", "descent/seed0"):
        (tmp_path / run).mkdir(parents=True)
        (tmp_path / run / "eval.json").write_text("{}")
    (tmp_path / "baseline" / "seed1").mkdir()  # still training: no eval.json yet
    found = [str(run.relative_to(tmp_path)) for run in find_runs(tmp_path)]
    assert found == ["baseline/seed0", "potential/seed1"]
