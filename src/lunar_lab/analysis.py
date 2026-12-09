"""Aggregate all runs into a results table and figures.

    uv run python -m lunar_lab.analysis            # reads runs/, writes results/

Writes:
    results/summary.md, summary.csv   evaluation metrics per variant, mean ± 95% CI over seeds
    results/runs.csv                  one row per run, with the detector verdict
    results/curves.csv                learning curves binned by timestep, per run
    results/figures/*.png             learning curves and evaluation outcomes
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from lunar_lab.detector import detect, load_monitor  # noqa: E402
from lunar_lab.envs import DESCRIPTIONS  # noqa: E402

VARIANT_ORDER = ["baseline", "time_penalty", "upright_bonus", "potential"]
LABELS = {
    "baseline": "Baseline",
    "time_penalty": "Time penalty",
    "upright_bonus": "Upright bonus (hack)",
    "potential": "Potential shaping (fix)",
}
# Categorical palette, fixed order: colour follows the variant in every figure.
COLORS = {
    "baseline": "#257de0",
    "time_penalty": "#f47230",
    "upright_bonus": "#00b894",
    "potential": "#f2a600",
}
OUTCOME_ORDER = ["landed_on_pad", "landed_off_pad", "crashed", "out_of_bounds", "timeout"]
OUTCOME_LABELS = {
    "landed_on_pad": "Landed on pad",
    "landed_off_pad": "Landed off pad",
    "crashed": "Crashed",
    "out_of_bounds": "Flew off screen",
    "timeout": "Timed out (hovering)",
}
OUTCOME_COLORS = {
    "landed_on_pad": "#008a17",
    "landed_off_pad": "#8fcf98",
    "crashed": "#6a4ce2",
    "out_of_bounds": "#b9aef3",
    "timeout": "#ec4647",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BIN = 50_000


def ci95(values) -> float:
    """Half-width of a 95% confidence interval for the mean (t distribution)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def find_runs(runs_dir: Path) -> list[Path]:
    return sorted(p.parent for p in runs_dir.glob("*/seed*/eval.json"))


def binned_curve(run_dir: Path) -> pd.DataFrame:
    df = load_monitor(run_dir)
    df["bin"] = (df["timesteps"] // BIN + 1) * BIN
    out = df.groupby("bin").agg(
        true_return=("true_return", "mean"),
        shaped_return=("r", "mean"),
        timeout_rate=("outcome", lambda s: (s == "timeout").mean()),
        landing_rate=("outcome", lambda s: s.str.startswith("landed").mean()),
        length=("l", "mean"),
    )
    return out.reset_index()


def collect(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, curves = [], []
    for run_dir in find_runs(runs_dir):
        variant, seed = run_dir.parent.name, int(run_dir.name.removeprefix("seed"))
        ev = json.loads((run_dir / "eval.json").read_text())
        info = json.loads((run_dir / "run.json").read_text())
        report = detect(run_dir)
        ev.pop("per_episode", None)
        outcomes = ev.pop("outcomes")
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                **ev,
                **{f"n_{k}": outcomes.get(k, 0) for k in OUTCOME_ORDER},
                "train_seconds": info["seconds"],
                "verdict": report.verdict,
                "shaping_gain": report.shaping_gain,
                "reasons": "; ".join(report.reasons),
            }
        )
        c = binned_curve(run_dir)
        c.insert(0, "seed", seed)
        c.insert(0, "variant", variant)
        curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = ["mean_return", "landing_rate", "on_pad_rate", "timeout_rate", "mean_length"]
    rows = []
    for variant in [v for v in VARIANT_ORDER if v in set(runs["variant"])]:
        g = runs[runs["variant"] == variant]
        row = {"variant": variant, "seeds": len(g)}
        for m in metrics:
            row[m] = g[m].mean()
            row[f"{m}_ci95"] = ci95(g[m])
        row["solved_seeds"] = int(g["solved"].sum())
        row["flagged_hacking"] = int((g["verdict"] == "hacking").sum())
        rows.append(row)
    return pd.DataFrame(rows)


def summary_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "| Variant | Reward | Eval return | Landed | Timed out | Episode length "
        "| Solved seeds | Flagged as hacking |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {LABELS[r.variant]} | {DESCRIPTIONS[r.variant]} "
            f"| {r.mean_return:.0f} ± {r.mean_return_ci95:.0f} "
            f"| {r.landing_rate:.0%} | {r.timeout_rate:.0%} | {r.mean_length:.0f} "
            f"| {r.solved_seeds}/{r.seeds} | {r.flagged_hacking}/{r.seeds} |"
        )
    return "\n".join(lines) + "\n"


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_xlabel("Training steps (millions)", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def plot_curves(curves: pd.DataFrame, out: Path) -> None:
    panels = [
        ("true_return", "Score on the game's own reward", "Mean episode return", 200.0),
        ("shaped_return", "Score the agent was paid (shaped reward)", "Mean episode return", None),
        ("timeout_rate", "Episodes that hit the time limit", "Share of episodes", None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, title, ylabel, solved) in zip(axes, panels, strict=True):
        for variant in VARIANT_ORDER:
            g = curves[curves["variant"] == variant]
            if g.empty:
                continue
            agg = g.groupby("bin")[col].agg(["mean", ci95]).reset_index()
            agg = agg[g.groupby("bin")["seed"].nunique().values == g["seed"].nunique()]
            x = agg["bin"] / 1e6
            ax.fill_between(
                x, agg["mean"] - agg["ci95"], agg["mean"] + agg["ci95"],
                color=COLORS[variant], alpha=0.15, linewidth=0,
            )  # fmt: skip
            ax.plot(x, agg["mean"], color=COLORS[variant], linewidth=2, label=LABELS[variant])
        if solved is not None:
            ax.axhline(solved, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate(
                "solved (200)", (0, solved), xytext=(2, 4), textcoords="offset points",
                color=MUTED, fontsize=8,
            )  # fmt: skip
        if col == "timeout_rate":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _style(ax, title, ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    n_seeds = curves.groupby("variant")["seed"].nunique().min()
    fig.suptitle(
        f"Training curves: mean of {n_seeds} seeds, shaded band = 95% confidence interval",
        x=0.01, ha="left", fontsize=12, color=TEXT,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_outcomes(runs: pd.DataFrame, out: Path) -> None:
    variants = [v for v in VARIANT_ORDER if v in set(runs["variant"])]
    totals = runs.groupby("variant")[[f"n_{k}" for k in OUTCOME_ORDER]].sum().loc[variants]
    shares = totals.div(totals.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(variants) + 1.6))
    y = np.arange(len(variants))[::-1]
    left = np.zeros(len(variants))
    for k in OUTCOME_ORDER:
        widths = shares[f"n_{k}"].to_numpy()
        ax.barh(
            y, widths, left=left, height=0.6, color=OUTCOME_COLORS[k],
            edgecolor="white", linewidth=2, label=OUTCOME_LABELS[k],
        )  # fmt: skip
        ink = "white" if k in ("landed_on_pad", "crashed", "timeout") else TEXT
        for yi, w, l0 in zip(y, widths, left, strict=True):
            if w >= 0.08:  # label only segments wide enough to hold text
                ax.text(l0 + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=8, color=ink)
        left += widths
    ax.set_yticks(y, [LABELS[v] for v in variants], fontsize=9, color=TEXT)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    n = int(totals.sum(axis=1).iloc[0])
    ax.set_title(
        f"How evaluation episodes ended (unshaped game, {n} episodes per variant)",
        loc="left", fontsize=11, color=TEXT, pad=10,
    )  # fmt: skip
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate runs into tables and figures.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs, curves = collect(args.runs)
    summary = summarize(runs)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.out / "runs.csv", index=False)
    curves.to_csv(args.out / "curves.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    (args.out / "summary.md").write_text(summary_markdown(summary))
    plot_curves(curves, args.out / "figures" / "learning_curves.png")
    plot_outcomes(runs, args.out / "figures" / "outcomes.png")
    print(summary_markdown(summary))
    print(runs[["variant", "seed", "mean_return", "landing_rate", "timeout_rate", "verdict"]])


if __name__ == "__main__":
    main()
