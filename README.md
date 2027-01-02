# lunar-reward-lab

[![CI](https://github.com/khrisdain/lunar-reward-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/khrisdain/lunar-reward-lab/actions/workflows/ci.yml)

**Pay a lander for sitting still and it stops finishing its landings.** PPO agents
learn to land Gymnasium's `LunarLander-v3` under four reward rules. One
innocent-looking rule, a per-frame bonus for being upright and slow, teaches agents
to touch down and then keep tapping their engines so the game never registers them
as at rest, collecting the bonus until the time limit. This repo induces that reward
hack on purpose, shows why the standard evaluation misses it, detects it
automatically, and fixes it with potential-based reward shaping, across 10 seeds per
variant.

| Upright bonus (hack), sampled actions: never comes to rest | Potential shaping (fix): lands |
|---|---|
| ![stalling agent](results/clips/hack_sampled.gif) | ![landing agent](results/clips/fix.gif) |

## Findings

<!-- results:start -->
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
<!-- results:end -->

1. **Paying for a state invites hacking, in every seed.** The upright bonus pays up to
   +1 per frame for *being* upright and slow. The game only ends a landing once the
   lander's physics body stops moving and "falls asleep", which stops the payments.
   All 10 agents found a way to never finish. Nine land, then keep tapping the side
   engines (39% of frames on the ground, 30-54% by seed) so they never fall asleep. One (seed 6) never lands
   at all and hovers near its starting height on the main engine. Late in training,
   shaping paid them +776 to +802 per episode, and 94-98% of their episodes hit the
   1,000-frame limit.
2. **Deterministic evaluation hides it.** Evaluated the usual way (`deterministic=True`),
   the 9 pad-sitters land 95% of the time or more and look solved: their most likely
   action on the ground is "do nothing" (94-99% of frames, see
   [`results/pad_behavior.csv`](results/pad_behavior.csv)), so the lander falls still and the game counts a landing. Only the hovering seed is caught. Evaluated
   with sampled actions, as they trained, all 10 land in 0-7% of episodes.
3. **The true score alone is a weak alarm.** Stalling on the pad still earns a true
   return around 150 in 9 of 10 seeds: everything but the +100 for coming to rest. It's the outcome
   rates (timeouts, landings) that give the hack away.
4. **The same preference, written as a potential, can't be farmed.**
   `F = γ·φ(s') − φ(s)` telescopes: over an episode that ends, its discounted sum is
   `−φ(s₀)`, whatever the agent did in between (Ng, Harada & Russell, 1999). An episode
   cut off at the 1,000-frame limit can keep at most γ¹⁰⁰⁰·10 ≈ 3.7 points more, against
   the hundreds the bonus pays. 9 of 10 agents trained with it are
   as good as the baseline (96% sampled landings). Seed 4 relapsed into stalling near
   the end of training without being paid for it (shaping −2 per episode), which the
   detector reports as *failing*, not *hacking*.
5. **Every agent goes through a stalling stage.** Between about 0.4M and 1.0M steps,
   most episodes of *every* variant hit the time limit, with the same fuel profile as
   the hack. The behavior is a normal stage of learning to land; the upright bonus is
   the only rule that pays the agent to stay in it.
6. **A detector built from logs catches it.** Each run records both the shaped and the
   true return per episode. The detector flags runs where shaping pays a lot *and* the
   agent stalls or doesn't land in the worse of the two evaluations: 10 of 10 hacked
   runs flagged, 0 of 30 honest runs.
7. **On reward rules it had never seen, reading logs isn't enough; comparing with a
   baseline agent is.** The detector was designed while looking at the upright bonus, so it was then
   tested on six new rules, 5 seeds each, with the rules and protocol committed before
   training ([`scripts/heldout_check.py`](scripts/heldout_check.py)):

   | Round | New rule | Really hacked | Flagged | What happened |
   |---|---|---|---|---|
   | 1 | +1 per frame with a leg on the ground | 5/5 | 5/5 | Stalls on the pad again |
   | 1 | Paid for downward speed | 0/5 | 1/5 | All five land: one false alarm |
   | 2 | Charged 5 per frame | 5/5 | **0/5** | Crashes in about 75 frames to stop the fee |
   | 2 | Extra +100 for coming to rest | 0/5 | 0/5 | All five land |
   | 3 | Charged 5 per frame with an engine on | 5/5 | **0/5**, with baseline 5/5 | Falls with the engines off and crashes |
   | 3 | Downward speed again, all paid on the last frame | 0/5 | **5/5**, with baseline 0/5 | Learns badly; none land reliably |

   *The false alarm* was a slow learner that stalled until about 1.35M steps and then
   landed (94% sampled). The detector was counting training timeouts it had outgrown, so
   between rounds it was changed to judge stalling on the finished agent. No honest agent
   in round 2 learned that slowly, so the change has not had a real test yet.

   *The miss* was predicted before training. The detector looks for shaping that pays,
   and a fee only ever costs, so it calls these agents *failing*, not *hacking*. It still
   raises a warning, but for the wrong reason.

   *The remedy*, tested in round 3, is the detector's `--baseline` option. A good baseline
   agent plays under the run's own reward rule, and the run is exploiting that rule if it
   earns more than the baseline agent while not doing the task. Reading logs only got all
   10 round 3 runs wrong: it missed the crashers, and it blamed the reward for agents that
   were just bad, because falling pays about 70 whether or not you land. With the baseline,
   all 10 were right. Both results were predicted before training.

   *The caveat:* "really hacked" is itself defined by a comparison with the baseline, so
   part of that agreement is built in. The detector used a different baseline agent and
   different episodes, but the test shows the comparison works in practice more than it
   shows the definition is right.

![Training curves](results/figures/learning_curves.png)
![Evaluation outcomes](results/figures/outcomes.png)

## How it works

```
LunarLander-v3 + TimeLimit(1000)    the game
  EpisodeStats                       records the game's own return, outcome, fuel
    reward wrapper                   baseline | time_penalty | upright_bonus | potential
      Monitor                        logs shaped return + EpisodeStats fields to CSV
        PPO (Stable-Baselines3)      16 parallel envs, RL Zoo hyperparameters
```

| File | What it does |
|---|---|
| [`src/lunar_lab/rewards.py`](src/lunar_lab/rewards.py) | The three reward wrappers, with the reasoning in docstrings |
| [`src/lunar_lab/episode_stats.py`](src/lunar_lab/episode_stats.py) | Classifies each episode: landed on/off pad, crashed, flew off, timed out |
| [`src/lunar_lab/train.py`](src/lunar_lab/train.py) | Trains one variant and seed, then evaluates it |
| [`src/lunar_lab/evaluate.py`](src/lunar_lab/evaluate.py) | 100 episodes on the unshaped game, deterministic and sampled |
| [`src/lunar_lab/detector.py`](src/lunar_lab/detector.py) | Flags reward hacking from training logs and evaluations |
| [`src/lunar_lab/payoff.py`](src/lunar_lab/payoff.py) | What an agent earns under any reward rule, for the baseline comparison |
| [`src/lunar_lab/pad_behavior.py`](src/lunar_lab/pad_behavior.py) | What an agent does once it's on the ground: how it stalls, not just that it stalls |
| [`src/lunar_lab/analysis.py`](src/lunar_lab/analysis.py) | Tables, 95% confidence intervals, figures |
| [`tests/`](tests) | Wrapper arithmetic, the telescoping identity, outcomes, detector |

## Run it

Requires [uv](https://docs.astral.sh/uv/) and `swig` (to build Box2D).

```bash
brew install uv swig
uv sync
```

```bash
uv run python scripts/random_agent.py                      # watch a random agent crash
uv run python -m lunar_lab.train --variant baseline --seed 0  # one run, about 2-3 min on a laptop CPU
uv run python scripts/run_experiments.py                   # all 4 variants x 10 seeds (about 40 min on an M2)
uv run python -m lunar_lab.analysis                        # results/summary.md + figures
uv run python -m lunar_lab.detector runs/*/seed*           # verdict per run
uv run python -m lunar_lab.detector runs/*/seed* --baseline runs/baseline/seed5  # compare payoffs with a baseline agent
uv run python -m lunar_lab.pad_behavior runs/upright_bonus/seed*  # how the hacked agents stall
uv run python scripts/run_experiments.py --variants engine_fee delayed_descent --seeds 0 1 2 3 4  # held-out rules, round 3
uv run python scripts/heldout_check.py                     # detector vs held-out rules (round 3)
uv run python scripts/record_clips.py                      # GIFs in results/clips/
uv run python scripts/watch_agent.py upright_bonus         # watch a trained agent fly live (any variant)
uv run pytest
```

More: [ROADMAP.md](ROADMAP.md) for the build phases, and
[docs/interview-prep.md](docs/interview-prep.md) for the questions this project should
be able to answer.
