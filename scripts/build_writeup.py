"""Package results/ into docs/writeup/ (data.json + clips) for the write-up page.

    uv run python scripts/build_writeup.py

Run after run_experiments.py, lunar_lab.analysis, heldout_check.py and record_clips.py.
docs/writeup/index.html reads data.json, so the page always shows the latest numbers.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from lunar_lab.analysis import COLORS, LABELS, VARIANT_ORDER, ci95
from lunar_lab.envs import DESCRIPTIONS

RESULTS = Path("results")
OUT = Path("docs/writeup")
METRICS = ["true_return", "shaped_return", "timeout_rate"]


def curves_by_variant(curves: pd.DataFrame) -> dict:
    out = {}
    for variant, g in curves.groupby("variant"):
        n_seeds = g["seed"].nunique()
        # keep only bins every seed reached, so the mean is always over all seeds
        complete = g.groupby("bin")["seed"].nunique()
        g = g[g["bin"].isin(complete[complete == n_seeds].index)]
        entry = {"bins": sorted(int(b) for b in g["bin"].unique())}
        for m in METRICS:
            agg = g.groupby("bin")[m].agg(["mean", ci95])
            entry[m] = {
                "mean": [round(float(v), 4) for v in agg["mean"]],
                "ci": [round(float(v), 4) for v in agg["ci95"]],
            }
        out[variant] = entry
    return out


def main() -> None:
    curves = pd.read_csv(RESULTS / "curves.csv")
    summary = pd.read_csv(RESULTS / "summary.csv")
    runs = pd.read_csv(RESULTS / "runs.csv")
    heldout = pd.concat(
        [pd.read_csv(RESULTS / f"heldout{r}.csv") for r in ("", "_round2", "_round3")],
        ignore_index=True,
    )
    config = yaml.safe_load(Path("configs/ppo.yaml").read_text())

    OUT.mkdir(parents=True, exist_ok=True)
    clips_out = OUT / "clips"
    clips_out.mkdir(exist_ok=True)
    for gif in sorted((RESULTS / "clips").glob("*.gif")):
        shutil.copy(gif, clips_out / gif.name)

    data = {
        "config": {
            "total_timesteps": config["total_timesteps"],
            "n_envs": config["n_envs"],
            "gamma": config["ppo"]["gamma"],
            "seeds": int(runs.groupby("variant")["seed"].nunique().min()),
            "eval_episodes": 100,
        },
        "variants": [
            {"key": v, "label": LABELS[v], "desc": DESCRIPTIONS[v], "color": COLORS[v]}
            for v in VARIANT_ORDER
        ],
        "curves": curves_by_variant(curves),
        "summary": json.loads(summary.to_json(orient="records")),
        "runs": json.loads(
            runs[
                [
                    "variant",
                    "seed",
                    "det_mean_return",
                    "sam_mean_return",
                    "det_landing_rate",
                    "sam_landing_rate",
                    "sam_timeout_rate",
                    "shaping_gain",
                    "late_timeout_rate",
                    "verdict",
                    "reasons",
                ]
            ]
            .sort_values(["variant", "seed"])
            .fillna("")
            .to_json(orient="records")
        ),
        "heldout": json.loads(heldout.to_json(orient="records")),
    }
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT / 'data.json'} and {len(list(clips_out.glob('*.gif')))} clips")


if __name__ == "__main__":
    main()
