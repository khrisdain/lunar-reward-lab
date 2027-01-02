# Roadmap

The resume claim this project earns:

> Trained PPO agents to land a rocket in Box2D, deliberately induced reward hacking
> (stalling on the pad to farm a shaped bonus), showed that standard deterministic
> evaluation hides it, built a log-based detector that flagged 10/10 hacked runs with
> 0/30 false alarms, and fixed it with potential-based reward shaping. 40 runs,
> 10 seeds per variant, 95% confidence intervals. Then tested the detector on unseen
> reward rules, found it missed agents that crash to avoid a fee (0/5), and added a
> baseline comparison that got 10/10 runs right on two further unseen rules, with the
> predictions committed before training.

All phases are built. Before an interview, work through
[docs/interview-prep.md](docs/interview-prep.md): every question there has an answer
that points to the code that backs it.

| Phase | What | Where | Status |
|---|---|---|---|
| 0 | Setup: uv, Python 3.12, Gymnasium 1.4 (Box2D), SB3 2.9, PyTorch | `pyproject.toml` | ✅ |
| 1 | Watch a random agent crash | `scripts/random_agent.py` | ✅ |
| 2 | Baseline PPO, config-driven, seeded, 16 parallel envs | `src/lunar_lab/train.py`, `configs/ppo.yaml` | ✅ |
| 3 | Evaluation on the unshaped game, deterministic **and** sampled | `src/lunar_lab/evaluate.py`, `episode_stats.py` | ✅ |
| 4 | Reward wrappers: time penalty, upright bonus (hack), potential shaping (fix) | `src/lunar_lab/rewards.py`, `tests/test_rewards.py` | ✅ |
| 5 | 4 variants × 10 seeds, learning curves with 95% CIs | `scripts/run_experiments.py`, `src/lunar_lab/analysis.py` | ✅ |
| 6 | Automatic reward-hack detector | `src/lunar_lab/detector.py`, `tests/test_detector.py` | ✅ |
| 7 | CI, clips, README, write-up page | `.github/workflows/ci.yml`, `scripts/record_clips.py`, `docs/writeup/` | ✅ |

## What the project found that the tutorial didn't promise

1. **The hack isn't hovering.** The tutorial predicts a hovering rocket. The agents
   found something sneakier: 9 of 10 land, then keep tapping the side engines so the
   physics body never "falls asleep", which is the game's condition for ending a
   landing. They sit on the pad collecting the bonus until the time limit. Only seed 6
   actually hovers, high above the pad.
2. **Deterministic evaluation hides it.** The 9 pad-sitters land 95%+ of the time
   when evaluated the usual SB3 way (`deterministic=True`): their most likely action
   while sitting is "do nothing", so they fall still. With sampled actions they land
   0-7% of the time.
3. **Every agent stalls for a while.** Around 0.4-1.0M steps most episodes of every
   variant hit the time limit. The upright bonus is the only rule that pays them to
   stay there.
4. **The true score alone is a weak alarm.** A stalling agent still earns a true
   return around 150. Outcome rates (timeouts, landings) are what give it away.
5. **One fix seed relapsed.** Potential-shaping seed 4 slid back into stalling late in
   training without any shaping payout. The detector calls it *failing*, not
   *hacking*, which is the distinction it was built to make.

6. **The detector catches stalling hacks and misses crashing ones.** On four reward rules
   it was not built on, it flagged 5 of 5 stalling hacks, 0 of 5 agents that crash on
   purpose to escape a per-frame fee, and 1 of 10 honest agents.
7. **Comparing with a baseline agent fixes that.** On two further rules, reading logs only
   got 10 of 10 runs wrong (5 missed hacks, 5 weak agents flagged as hacking); comparing each
   agent with a baseline agent on the modified reward got 10 of 10 right. "Really hacked"
   is defined by a similar comparison, so part of this is built in.

## Possible next steps

- Judge "really hacked" in a way that doesn't involve a baseline agent, such as people
  watching clips, so the test of the baseline comparison is fully independent.
- Test the round 1 fix (judging stalling on the finished agent) on slow learners that do
  end up landing. Three rounds have produced only one, the run that prompted the fix.
- Sweep the bonus size: find the smallest per-frame bonus that still causes stalling.
- Train longer (3M steps) to see whether potential-shaping seed 4's relapse persists.
- Compare PPO with DQN on the same variants.
- Push the trained models to the Hugging Face Hub with model cards.
