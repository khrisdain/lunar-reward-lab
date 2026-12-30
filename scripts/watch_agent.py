"""Watch a trained agent fly live in the game window.

    uv run python scripts/watch_agent.py                          # baseline: lands
    uv run python scripts/watch_agent.py upright_bonus            # the hack: never comes to rest
    uv run python scripts/watch_agent.py upright_bonus --greedy   # same agent, hack hidden
    uv run python scripts/watch_agent.py potential                # the fix: lands

Needs a trained model in runs/<variant>/seed<N>/ (see lunar_lab.train). Actions are
sampled from the policy, as in training; --greedy always takes the most likely action.
Every variant faces the same terrains, so runs can be compared. Press Ctrl+C to stop.
"""

import argparse
import time
from pathlib import Path

from stable_baselines3 import PPO

from lunar_lab.envs import DESCRIPTIONS, VARIANTS, make_env

FIRST_EPISODE_SEED = 20_000  # same terrains as record_clips.py; never used in evaluation
HOLD_SECONDS = 1.0  # keep the final frame visible before the next episode starts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("variant", nargs="?", choices=sorted(VARIANTS), default="baseline")
    parser.add_argument("--seed", type=int, default=0, help="which training seed's agent to watch")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--greedy", action="store_true", help="always take the most likely action")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--no-render", action="store_true", help="skip the game window")
    args = parser.parse_args()

    model_path = args.runs / args.variant / f"seed{args.seed}" / "model.zip"
    if not model_path.exists():
        parser.error(
            f"no trained model at {model_path}. Train it first (about 3 minutes):\n"
            f"  uv run python -m lunar_lab.train --variant {args.variant} --seed {args.seed}"
        )
    model = PPO.load(model_path, device="cpu")
    model.set_random_seed(FIRST_EPISODE_SEED)  # makes sampled actions repeatable

    mode = "greedy" if args.greedy else "sampled"
    print(f"{args.variant} seed {args.seed}, {mode} actions. Trained on: "
          f"{DESCRIPTIONS[args.variant]}")  # fmt: skip

    # Always the unshaped game, so the score shown is the game's own.
    env = make_env("baseline", render_mode=None if args.no_render else "human")
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=FIRST_EPISODE_SEED + episode)
            done, steps = False, 0
            while not done:
                action, _ = model.predict(obs, deterministic=args.greedy)
                obs, _, terminated, truncated, info = env.step(int(action))
                steps += 1
                done = terminated or truncated
            print(
                f"Episode {episode + 1}: {info['outcome']:14} | "
                f"score {info['true_return']:6.1f} | steps {steps:4d}",
                flush=True,
            )
            if not args.no_render:
                time.sleep(HOLD_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
