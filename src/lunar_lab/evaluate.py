"""Score a trained agent on the game's own reward, with no shaping switched on.

A shaped reward can flatter an agent: the stalling agent earns a big *shaped* score
while never finishing a landing. So evaluation always uses the "baseline" variant, whatever the
agent was trained on, and it reports behaviour (how episodes ended, fuel used) as
well as the score.

Each run is evaluated two ways:

    eval.json             deterministic: always the most likely action (SB3's usual choice)
    eval_stochastic.json  sampled: actions drawn from the policy, exactly as in training

They can disagree sharply. The hacked agent sits on the pad and stays awake by
randomly tapping its side engines. Forced to always pick its single favourite action
(do nothing), it falls still, the game counts a landing, and the hack disappears.
Deterministic evaluation alone would hide it.

    uv run python -m lunar_lab.evaluate runs/upright_bonus/seed0
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from lunar_lab.envs import make_env
from lunar_lab.episode_stats import Outcome

SOLVED_THRESHOLD = 200.0
EVAL_SEED = 10_000  # disjoint from training seeds, and the same for every agent


def run_episodes(
    model, n_episodes: int = 100, seed: int = EVAL_SEED, deterministic: bool = True
) -> list[dict]:
    """Play `n_episodes` on the unshaped game and return per-episode stats."""
    env = make_env("baseline")
    env.action_space.seed(seed)
    model.set_random_seed(seed)  # makes sampled actions repeatable
    episodes = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        steps = 0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _reward, terminated, truncated, info = env.step(int(action))
            steps += 1
            done = terminated or truncated
        episodes.append(
            {
                "return": info["true_return"],
                "length": steps,
                "outcome": info["outcome"],
                "main_fires": info["main_fires"],
                "side_fires": info["side_fires"],
            }
        )
    env.close()
    return episodes


def summarize(episodes: list[dict]) -> dict:
    """Turn per-episode stats into the metrics table from the roadmap."""
    n = len(episodes)
    returns = np.array([e["return"] for e in episodes])
    outcomes = Counter(e["outcome"] for e in episodes)

    def rate(*names: Outcome) -> float:
        return sum(outcomes[str(o)] for o in names) / n

    std = float(returns.std(ddof=1)) if n > 1 else 0.0
    return {
        "episodes": n,
        "mean_return": float(returns.mean()),
        "std_return": std,
        "ci95_return": 1.96 * std / math.sqrt(n),
        "solved": bool(returns.mean() >= SOLVED_THRESHOLD),
        "landing_rate": rate(Outcome.LANDED_ON_PAD, Outcome.LANDED_OFF_PAD),
        "on_pad_rate": rate(Outcome.LANDED_ON_PAD),
        "crash_rate": rate(Outcome.CRASHED, Outcome.OUT_OF_BOUNDS),
        "timeout_rate": rate(Outcome.TIMEOUT),
        "mean_length": float(np.mean([e["length"] for e in episodes])),
        "mean_main_fires": float(np.mean([e["main_fires"] for e in episodes])),
        "mean_side_fires": float(np.mean([e["side_fires"] for e in episodes])),
        "outcomes": dict(outcomes),
    }


def eval_file(deterministic: bool) -> str:
    return "eval.json" if deterministic else "eval_stochastic.json"


def evaluate_run(run_dir: Path, n_episodes: int = 100, deterministic: bool = True) -> dict:
    """Evaluate `run_dir/model.zip` and write eval.json or eval_stochastic.json."""
    model = PPO.load(run_dir / "model.zip", device="cpu")
    episodes = run_episodes(model, n_episodes, deterministic=deterministic)
    metrics = summarize(episodes)
    out = run_dir / eval_file(deterministic)
    out.write_text(json.dumps({**metrics, "per_episode": episodes}, indent=2))
    return metrics


def format_metrics(m: dict) -> str:
    return (
        f"return {m['mean_return']:7.1f} ± {m['ci95_return']:5.1f} | "
        f"landed {m['landing_rate']:4.0%} (pad {m['on_pad_rate']:4.0%}) | "
        f"crash {m['crash_rate']:4.0%} | timeout {m['timeout_rate']:4.0%} | "
        f"length {m['mean_length']:5.0f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained runs on the unshaped game.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        for deterministic in (True, False):
            mode = "deterministic" if deterministic else "sampled      "
            metrics = evaluate_run(run_dir, args.episodes, deterministic)
            print(f"{run_dir} {mode}: {format_metrics(metrics)}")


if __name__ == "__main__":
    main()
