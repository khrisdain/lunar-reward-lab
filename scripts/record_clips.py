"""Record GIF clips of trained agents for the README and write-up.

    uv run python scripts/record_clips.py          # needs runs/ from run_experiments.py

Each clip is one episode on the unshaped game. For each clip we look through episode
seeds until we find one that shows the clip's typical outcome (for example the hacked
agent timing out), so the clip matches what the evaluation numbers say happens most.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from stable_baselines3 import PPO

from lunar_lab.envs import make_env

# (file name, run, deterministic, wanted outcomes, caption)
CLIPS = [
    ("random_agent", None, False, ("crashed", "out_of_bounds"), "Random actions: crash"),
    ("baseline", "baseline", True, ("landed_on_pad",), "Baseline: lands"),
    (
        "hack_sampled",
        "upright_bonus",
        False,
        ("timeout",),
        "Upright bonus, sampled: never comes to rest",
    ),
    ("hack_greedy", "upright_bonus", True, ("landed_on_pad",), "Upright bonus, greedy: lands"),
    ("fix", "potential", True, ("landed_on_pad",), "Potential shaping: lands"),
]
FRAME_STEP = 2  # keep every 2nd frame: 50 fps game -> 25 fps clip
SCALE = 0.5


def play(model, seed: int, deterministic: bool) -> tuple[list[np.ndarray], str]:
    env = make_env("baseline", render_mode="rgb_array")
    env.action_space.seed(seed)
    if model is not None:
        model.set_random_seed(seed)
    obs, _ = env.reset(seed=seed)
    frames, done, t = [env.render()], False, 0
    while not done:
        if model is None:
            action = env.action_space.sample()
        else:
            action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(int(action))
        t += 1
        if t % FRAME_STEP == 0:
            frames.append(env.render())
        done = terminated or truncated
    frames.append(env.render())
    env.close()
    return frames, info["outcome"]


def save_gif(frames: list[np.ndarray], path: Path) -> None:
    h, w = frames[0].shape[:2]
    size = (int(w * SCALE), int(h * SCALE))
    images = [Image.fromarray(f).resize(size, Image.Resampling.LANCZOS) for f in frames]
    # Hold the last frame for a second so the ending is visible before the loop restarts.
    durations = [1000 * FRAME_STEP // 50] * (len(images) - 1) + [1000]
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0, help="which training seed's agents to film")
    parser.add_argument("--out", type=Path, default=Path("results/clips"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name, variant, deterministic, wanted, caption in CLIPS:
        model = None
        if variant is not None:
            model = PPO.load(args.runs / variant / f"seed{args.seed}" / "model.zip", device="cpu")
        for episode_seed in range(20_000, 20_050):
            frames, outcome = play(model, episode_seed, deterministic)
            if outcome in wanted:
                break
        path = args.out / f"{name}.gif"
        save_gif(frames, path)
        size_mb = path.stat().st_size / 1e6
        print(f"{path} ({caption}; {outcome}, {len(frames)} frames, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
