"""Train PPO on one reward variant with one seed, then evaluate it on the unshaped game.

    uv run python -m lunar_lab.train --variant baseline --seed 0
    uv run python -m lunar_lab.train --variant upright_bonus --seed 0 --timesteps 200000

Writes to runs/<variant>/seed<N>/:
    model.zip     the trained policy
    monitor/      one CSV per parallel env: shaped return, true return, outcome per episode
    run.json      what was run, how long it took
    eval.json             100 deterministic episodes on the unshaped game (see evaluate.py)
    eval_stochastic.json  the same with sampled actions, as the agent behaved in training
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from lunar_lab.envs import VARIANTS, make_env
from lunar_lab.evaluate import evaluate_run, format_metrics

DEFAULT_CONFIG = Path("configs/ppo.yaml")


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def train(
    variant: str,
    seed: int,
    config: dict,
    out_dir: Path = Path("runs"),
    total_timesteps: int | None = None,
    eval_episodes: int = 100,
    verbose: int = 0,
) -> dict:
    """Train one run, evaluate it both ways, and return the deterministic metrics."""
    # A 64x64 network is too small to benefit from threads or the GPU; one thread
    # per run lets several runs train side by side on separate cores.
    torch.set_num_threads(1)

    run_dir = out_dir / variant / f"seed{seed}"
    gamma = config["ppo"]["gamma"]
    steps = total_timesteps or config["total_timesteps"]

    # DummyVecEnv steps the copies one after another in this process. The game is
    # cheap to simulate, so this beats the overhead of one process per copy.
    env = DummyVecEnv(
        [
            # i=i binds the current value; a plain closure would see the last i.
            lambda i=i: make_env(variant, gamma, monitor_file=run_dir / "monitor" / f"env{i}")
            for i in range(config["n_envs"])
        ]
    )
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **config["ppo"])

    start = time.perf_counter()
    model.learn(total_timesteps=steps)
    elapsed = time.perf_counter() - start
    model.save(run_dir / "model.zip")
    env.close()

    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "seed": seed,
                "timesteps": steps,
                "seconds": round(elapsed, 1),
                "steps_per_second": round(steps / elapsed),
                "config": config,
            },
            indent=2,
        )
    )
    evaluate_run(run_dir, eval_episodes, deterministic=False)
    return evaluate_run(run_dir, eval_episodes, deterministic=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3.")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="baseline")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, help="override total_timesteps from config")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--eval-episodes", type=int, default=100)
    args = parser.parse_args()

    metrics = train(
        args.variant,
        args.seed,
        load_config(args.config),
        out_dir=args.out,
        total_timesteps=args.timesteps,
        eval_episodes=args.eval_episodes,
        verbose=1,
    )
    print(f"\n{args.variant} seed {args.seed}: {format_metrics(metrics)}")


if __name__ == "__main__":
    main()
