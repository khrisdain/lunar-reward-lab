"""Train every reward variant on several seeds, in parallel, then aggregate.

    uv run python scripts/run_experiments.py                 # 4 variants x 10 seeds
    uv run python scripts/run_experiments.py --seeds 0 1 --variants baseline potential

Runs that already have an eval.json are skipped, so an interrupted sweep can resume.
Each run uses one CPU core; --workers sets how many train at once.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lunar_lab.analysis import VARIANT_ORDER
from lunar_lab.evaluate import format_metrics
from lunar_lab.train import DEFAULT_CONFIG, load_config, train


def run_one(variant: str, seed: int, config: dict, out: Path, timesteps: int | None) -> tuple:
    start = time.perf_counter()
    metrics = train(variant, seed, config, out_dir=out, total_timesteps=timesteps)
    return variant, seed, metrics, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", nargs="+", default=VARIANT_ORDER)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--timesteps", type=int, help="override total_timesteps from config")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()

    config = load_config(args.config)
    jobs = [
        (v, s)
        for s in args.seeds
        for v in args.variants
        if not (args.out / v / f"seed{s}" / "eval.json").exists()
    ]
    print(f"{len(jobs)} runs to train with {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, v, s, config, args.out, args.timesteps) for v, s in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            variant, seed, metrics, secs = future.result()
            print(
                f"[{done}/{len(jobs)}] {variant:13} seed {seed} ({secs / 60:4.1f} min): "
                f"{format_metrics(metrics)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
