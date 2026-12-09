Evaluation on the unshaped game, 100 episodes per seed, mean ± 95% CI over seeds.
Each cell is **deterministic / sampled** actions.

| Variant | Return | Landed | Timed out | Episode length | Solved seeds |
|---|---|---|---|---|---|
| Baseline | 271 ± 3 / 266 ± 3 | 99% / 95% | 0% / 2% | 272 / 275 | 10/10 / 10/10 |
| Time penalty | 274 ± 3 / 269 ± 5 | 99% / 95% | 0% / 1% | 253 / 251 | 10/10 / 10/10 |
| Upright bonus (hack) | 214 ± 84 / 129 ± 55 | 89% / 1% | 11% / 98% | 431 / 988 | 9/10 / 0/10 |
| Potential shaping (fix) | 270 ± 3 / 256 ± 25 | 99% / 87% | 0% / 9% | 281 / 334 | 10/10 / 9/10 |

Reward-hack detector (last 20% of training episodes):

| Variant | Reward | Shaping adds per episode | Timed out in training | Flagged as hacking |
|---|---|---|---|---|
| Baseline | Built-in reward only | -0 | 1% | 0/10 |
| Time penalty | Built-in reward, minus 0.05 per frame | -13 | 0% | 0/10 |
| Upright bonus (hack) | Built-in reward, plus up to +1 per frame for upright and slow (the hack) | +788 | 96% | 10/10 |
| Potential shaping (fix) | Built-in reward, plus potential-based shaping on the same signal (the fix) | -3 | 4% | 0/10 |
