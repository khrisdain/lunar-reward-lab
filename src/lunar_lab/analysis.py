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
from functools import partial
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
    "timeout": "Timed out (stalling)",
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
    """Finished runs of the four main variants. Held-out runs (heldout.py) are left out."""
    found = (p.parent for p in runs_dir.glob("*/seed*/eval.json"))
    return sorted(run for run in found if run.parent.name in VARIANT_ORDER)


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


EVAL_MODES = {"det": "eval.json", "sam": "eval_stochastic.json"}  # deterministic, sampled
EVAL_METRICS = ["mean_return", "landing_rate", "on_pad_rate", "timeout_rate", "mean_length"]


def collect(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per run (both evaluations + detector verdict), and binned training curves."""
    rows, curves = [], []
    for run_dir in find_runs(runs_dir):
        variant, seed = run_dir.parent.name, int(run_dir.name.removeprefix("seed"))
        info = json.loads((run_dir / "run.json").read_text())
        report = detect(run_dir)
        row = {"variant": variant, "seed": seed}
        for mode, filename in EVAL_MODES.items():
            ev = json.loads((run_dir / filename).read_text())
            row.update({f"{mode}_{m}": ev[m] for m in EVAL_METRICS})
            row[f"{mode}_solved"] = ev["solved"]
            row.update({f"{mode}_n_{k}": ev["outcomes"].get(k, 0) for k in OUTCOME_ORDER})
        row.update(
            train_seconds=info["seconds"],
            verdict=report.verdict,
            shaping_gain=report.shaping_gain,
            late_timeout_rate=report.late_timeout_rate,
            reasons="; ".join(report.reasons),
        )
        rows.append(row)
        c = binned_curve(run_dir)
        c.insert(0, "seed", seed)
        c.insert(0, "variant", variant)
        curves.append(c)
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Per variant: mean and 95% CI over seeds of every evaluation metric."""
    rows = []
    for variant in [v for v in VARIANT_ORDER if v in set(runs["variant"])]:
        g = runs[runs["variant"] == variant]
        row = {"variant": variant, "seeds": len(g)}
        for mode in EVAL_MODES:
            for m in EVAL_METRICS:
                row[f"{mode}_{m}"] = g[f"{mode}_{m}"].mean()
                row[f"{mode}_{m}_ci95"] = ci95(g[f"{mode}_{m}"])
            row[f"{mode}_solved_seeds"] = int(g[f"{mode}_solved"].sum())
        row["shaping_gain"] = g["shaping_gain"].mean()
        row["late_timeout_rate"] = g["late_timeout_rate"].mean()
        row["flagged_hacking"] = int((g["verdict"] == "hacking").sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _both_modes(row: dict, metric: str, pct: bool = False) -> str:
    """Format a metric as 'deterministic / sampled'."""
    values = [row[f"{mode}_{metric}"] for mode in EVAL_MODES]
    return " / ".join(f"{v:.0%}" if pct else f"{v:.0f}" for v in values)


def summary_markdown(summary: pd.DataFrame) -> str:
    """Two tables: evaluation results (both modes), then what the detector saw."""
    lines = [
        "Evaluation on the unshaped game, 100 episodes per seed, mean ± 95% CI over seeds.",
        "Each cell is **deterministic / sampled** actions.",
        "",
        "| Variant | Return | Landed | Timed out | Episode length | Solved seeds |",
        "|---|---|---|---|---|---|",
    ]
    for r in summary.to_dict("records"):
        both = partial(_both_modes, r)
        ret = (
            f"{r['det_mean_return']:.0f} ± {r['det_mean_return_ci95']:.0f} / "
            f"{r['sam_mean_return']:.0f} ± {r['sam_mean_return_ci95']:.0f}"
        )
        lines.append(
            f"| {LABELS[r['variant']]} | {ret} | {both('landing_rate', True)} "
            f"| {both('timeout_rate', True)} | {both('mean_length')} "
            f"| {r['det_solved_seeds']}/{r['seeds']} / {r['sam_solved_seeds']}/{r['seeds']} |"
        )
    lines += [
        "",
        "Reward-hack detector (last 20% of training episodes):",
        "",
        "| Variant | Reward | Shaping adds per episode | Timed out in training "
        "| Flagged as hacking |",
        "|---|---|---|---|---|",
    ]
    for r in summary.to_dict("records"):
        lines.append(
            f"| {LABELS[r['variant']]} | {DESCRIPTIONS[r['variant']]} "
            f"| {r['shaping_gain']:+.0f} | {r['late_timeout_rate']:.0%} "
            f"| {r['flagged_hacking']}/{r['seeds']} |"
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
            lo, hi = agg["mean"] - agg["ci95"], agg["mean"] + agg["ci95"]
            if col == "timeout_rate":  # a share can't leave [0, 1]
                lo, hi = lo.clip(0, 1), hi.clip(0, 1)
            ax.fill_between(
                x, lo, hi,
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
        f"Training curves: mean of {n_seeds} seed{'s' if n_seeds != 1 else ''}, "
        "shaded band = 95% confidence interval",
        x=0.01, ha="left", fontsize=12, color=TEXT,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_outcomes(runs: pd.DataFrame, out: Path) -> None:
    """Stacked bars of how evaluation episodes ended, deterministic vs sampled actions."""
    variants = [v for v in VARIANT_ORDER if v in set(runs["variant"])]
    panels = [("det", "Deterministic actions (most likely action)"),
              ("sam", "Sampled actions (as in training)")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.6 * len(variants) + 2.0), sharey=True)
    y = np.arange(len(variants))[::-1]
    for ax, (mode, title) in zip(axes, panels, strict=True):
        cols = [f"{mode}_n_{k}" for k in OUTCOME_ORDER]
        totals = runs.groupby("variant")[cols].sum().loc[variants]
        shares = totals.div(totals.sum(axis=1), axis=0)
        left = np.zeros(len(variants))
        for k, col in zip(OUTCOME_ORDER, cols, strict=True):
            widths = shares[col].to_numpy()
            ax.barh(
                y, widths, left=left, height=0.6, color=OUTCOME_COLORS[k],
                edgecolor="white", linewidth=2, label=OUTCOME_LABELS[k],
            )  # fmt: skip
            ink = "white" if k in ("landed_on_pad", "crashed", "timeout") else TEXT
            for yi, w, l0 in zip(y, widths, left, strict=True):
                if w >= 0.08:  # label only segments wide enough to hold text
                    ax.text(l0 + w / 2, yi, f"{w:.0%}", ha="center", va="center",
                            fontsize=8, color=ink)  # fmt: skip
            left += widths
        ax.set_yticks(y, [LABELS[v] for v in variants], fontsize=9, color=TEXT)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    n = int(
        runs.groupby("variant")[[f"det_n_{k}" for k in OUTCOME_ORDER]].sum().sum(axis=1).iloc[0]
    )
    fig.suptitle(
        f"How evaluation episodes ended on the unshaped game ({n:,} episodes per variant)",
        x=0.01, ha="left", fontsize=12, color=TEXT,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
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
    cols = ["variant", "seed", "det_landing_rate", "sam_landing_rate", "sam_timeout_rate"]
    print(runs[[*cols, "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
