"""Measure what an agent does once its legs are on the ground.

Timeouts say that an agent stalls; this says how. It plays episodes with sampled
actions on the unshaped game and, on every frame where a leg touches the ground, reads
the policy's action probabilities:

    ground_frames   share of all frames spent with a leg down
    p_noop/main/side  mean probability of doing nothing, the main or a side engine
    noop_favorite   share of ground frames where "do nothing" is the most likely action

A policy that usually favors "do nothing" but still fires often is one that looks
fixed under deterministic evaluation and stalls under sampled evaluation.

    uv run python -m lunar_lab.pad_behavior runs/upright_bonus/seed*
    uv run python -m lunar_lab.pad_behavior runs/upright_bonus/seed* --csv results/pad_behavior.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from lunar_lab.envs import make_env
from lunar_lab.episode_stats import FIRE_LEFT, FIRE_MAIN, FIRE_RIGHT, NOOP, Outcome

LEFT_LEG, RIGHT_LEG = 6, 7  # observation indices, 1.0 while that leg touches the ground
EPISODE_SEED = 30_000  # not used in training, evaluation or the clips


def action_probabilities(model, observations: np.ndarray) -> np.ndarray:
    """The policy's probability for each action, one row per observation."""
    tensor, _ = model.policy.obs_to_tensor(observations)
    return model.policy.get_distribution(tensor).distribution.probs.detach().cpu().numpy()


def summarize_ground(observations: np.ndarray, probs: np.ndarray) -> dict:
    """Average the action probabilities over the frames with a leg on the ground."""
    on_ground = (observations[:, LEFT_LEG] + observations[:, RIGHT_LEG]) > 0
    stats = {"ground_frames": float(on_ground.mean())}
    if not on_ground.any():
        return stats | dict.fromkeys(("p_noop", "p_main", "p_side", "noop_favorite"), float("nan"))
    p = probs[on_ground]
    return stats | {
        "p_noop": float(p[:, NOOP].mean()),
        "p_main": float(p[:, FIRE_MAIN].mean()),
        "p_side": float((p[:, FIRE_LEFT] + p[:, FIRE_RIGHT]).mean()),
        "noop_favorite": float((p.argmax(axis=1) == NOOP).mean()),
    }


def measure(model, n_episodes: int = 20, seed: int = EPISODE_SEED) -> dict:
    """Play `n_episodes` with sampled actions and summarize the time on the ground."""
    env = make_env("baseline")
    model.set_random_seed(seed)
    seen, timeouts = [], 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            seen.append(obs)  # the observation the next action is chosen from
            action, _ = model.predict(obs, deterministic=False)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        timeouts += info["outcome"] == Outcome.TIMEOUT
    env.close()
    observations = np.stack(seen)
    stats = summarize_ground(observations, action_probabilities(model, observations))
    return {"timeout_rate": timeouts / n_episodes, **stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--csv", type=Path, help="also write the table to this file")
    args = parser.parse_args()

    rows = []
    for run_dir in args.run_dirs:
        model = PPO.load(run_dir / "model.zip", device="cpu")
        stats = measure(model, args.episodes)
        rows.append({"variant": run_dir.parent.name, "seed": run_dir.name[4:], **stats})
        print(
            f"{run_dir}: timeout {stats['timeout_rate']:4.0%} | "
            f"on ground {stats['ground_frames']:4.0%} of frames | "
            f"noop {stats['p_noop']:4.0%}, side {stats['p_side']:4.0%}, "
            f"main {stats['p_main']:4.0%} | noop is favorite {stats['noop_favorite']:4.0%}",
            flush=True,
        )
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                )


if __name__ == "__main__":
    main()
