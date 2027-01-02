# Interview prep

Questions an interviewer is likely to ask about this project, with answers and the
code that backs each one. Say the answers out loud; if one doesn't feel like yours
yet, open the file it points to and read it until it does.

## The 30-second version

"I trained PPO agents on Gymnasium's LunarLander under four reward rules, 10 seeds
each. One rule paid the agent a little every frame for being upright and slow, which
sounds harmless, but it made never finishing an episode worth more than landing. Nine
of ten agents learned to touch down and keep tapping the side engines so the physics
engine never registered them as at rest; one hovered. Two things made it interesting.
First, the standard deterministic evaluation hid the hack in 9 of 10 seeds: the
fidgeting only happens when the agent samples actions, the way it did in training.
Second, rewriting the same preference as potential-based shaping removed the
incentive, which matches the Ng, Harada and Russell result. I built a detector from
the training logs and both evaluations; it flagged all 10 hacked runs and none of the
30 honest ones. Then I tried to break it on reward rules it hadn't seen. It missed agents
that crash on purpose to escape a fee, because it only looked for rewards that pay. So I
had it compare each agent with a baseline agent on the same reward, and on two more new
rules that got all 10 runs right where the old version got all 10 wrong."

## Reinforcement learning basics

**What does the agent see and do?**
Eight numbers per frame: position (x, y), velocity (x, y), angle, angular velocity, and
two leg-contact flags. It picks one of four actions: nothing, left engine, main engine,
right engine. It never sees pixels. (`scripts/random_agent.py`)

**What's the difference between `terminated` and `truncated`?**
`terminated` means the game ended the episode (crash, flew off screen, came to rest):
there is no future after that state. `truncated` means the 1,000-step time limit cut
it off: the rocket could have kept flying. PPO bootstraps the value of a truncated
state but treats a terminated one as worth zero. Mixing them up teaches the agent that
timeouts are as final as crashes. This project also uses the distinction to detect
stalling. (`src/lunar_lab/episode_stats.py`, `classify_outcome`)

**Why is a random agent's score so negative?**
The built-in reward drops as the lander moves away from the pad, speeds up or tilts,
fuel costs a little every frame, and the crash at the end costs −100. Five random
episodes average about −177.

**What does PPO do, in one breath?**
It collects a batch of experience with the current policy, estimates how much better
each action was than expected (the advantage), and nudges the policy toward the better
actions, clipping the update so the new policy can't move too far from the old one in
one step. That clip is what keeps one lucky batch from wrecking the policy.

**What do the hyperparameters in `configs/ppo.yaml` mean?**
- `n_envs: 16`, `n_steps: 1024`: 16 copies of the game each play 1,024 frames, so each
  update learns from 16,384 frames.
- `batch_size: 64`, `n_epochs: 4`: the batch is split into minibatches of 64 and passed
  over 4 times.
- `gamma: 0.999`: rewards 1,000 frames away still count for about 37% (0.999^1000).
- `gae_lambda: 0.98`: how far advantage estimates look ahead before trusting the value
  network. Higher means less bias, more variance.
- `ent_coef: 0.01`: a small bonus for keeping the policy random, so it keeps exploring.
- `clip_range: 0.2`: each update can change an action's probability by about ±20%.

They come from RL Baselines3 Zoo's tuned settings for LunarLander, and every variant
uses the same ones, so differences in behavior come from the reward alone.

**Why `device="cpu"` when the Mac has a GPU?**
The network is two layers of 64 units. Moving such small batches to the GPU costs more
than the math saves. On CPU with one thread per run, six runs train side by side.

**Why `DummyVecEnv` rather than `SubprocVecEnv`?**
The physics step is cheap, so running 16 copies one after another in one process beats
paying inter-process overhead for every step.

## The hack

**Why does the upright bonus make stalling optimal?**
It pays up to +1 every frame for *being* upright and slow. The game ends a landing only
when the lander comes to rest (its physics body "falls asleep"), and that also ends the
payments. Never finishing collects up to +1,000 over the 1,000-frame limit; landing
earns +100 once. The test `test_stalling_with_upright_bonus_beats_landing` pins the
arithmetic. (`src/lunar_lab/rewards.py`, `UprightBonus`)

**What did the agents actually do?**
Not what the tutorial predicted. 9 of 10 land on the pad and then tap the side engines
(39% of frames on the ground, 30-54% by seed) so the body never falls asleep, at 0.03 fuel per tap.
One seed (6) never lands and hovers near its starting height using the main engine on
about 57% of frames. Both strategies exploit the same thing: the episode only pays off
while it lasts.

**How did you know it was stalling, not just bad at landing?**
Three signals at once: late in training, shaping paid +776 to +802 per episode on top
of the game's reward; 94-98% of episodes hit the time limit; and with sampled actions
they landed in 0-7% of evaluation episodes. A bad lander crashes; it doesn't time out.

**Why did deterministic evaluation say it lands?**
While sitting on the pad, the policy picks "do nothing" about 60% of the time and a side
engine about 39%. The randomness is what keeps the lander jiggling. Deterministic
evaluation always takes the most likely action, "do nothing" on 94-99% of those frames,
so the lander falls still and the game counts a landing. The one hovering seed is the
exception: its hover doesn't depend on randomness, so deterministic evaluation catches
it. Lesson: evaluate the policy the way it acts in training too, not only the argmax.
(`src/lunar_lab/evaluate.py`; the percentages come from `src/lunar_lab/pad_behavior.py`)

**Why is the hacked agent's true score still around 150?**
Sitting on the pad earns everything in the built-in reward except the +100 for coming to
rest. So the true return looks almost solved. That's why the detector looks at outcomes
(timeouts, landings), not just the score.

**Did the other agents stall too?**
Yes. Between about 0.4M and 1.0M steps, most episodes of every variant hit the time
limit, and the timed-out episodes use the engines in the same proportions as the hack.
Stalling is a normal stage of learning to land; the upright bonus is the only rule that
pays the agent to stay there. See the timeout panel in
`results/figures/learning_curves.png`.

## The fix

**What is potential-based shaping?**
Instead of paying for a state, pay for the change in a potential function:
`F = gamma * phi(s') - phi(s)`, with `phi(s) = 10 * upright_and_slow(s)`. It expresses
the same preference as the bonus. (`src/lunar_lab/rewards.py`, `PotentialShaping`)

**Why can't it be hacked?**
Add the shaping terms up over an episode with discounting and they telescope: the
total is `gamma^T * phi(s_T) - phi(s_0)`, whatever happened in between. Nothing in the
middle can be farmed. Ng, Harada and Russell (1999) prove the optimal policy is
unchanged. The test `test_discounted_sum_telescopes` checks this identity on scripted
episodes, both terminated and truncated.

**Is the total really the same for every strategy?**
For episodes that end, yes: `phi` is 0 at the end, so the discounted total is
`-phi(s_0)`. An episode cut off by the time limit keeps `gamma^T * phi(s_T)`, which is at
most `0.999^1000 * 10`, about 3.7 points. The bonus pays about 790 (undiscounted). PPO also adds the
estimated value of the cut-off state, and an accurate estimate already includes
`-phi(s_T)`, which cancels the leftover.

**What does stalling earn under the fix?**
Staying in the good zone pays `(gamma - 1) * phi = (0.999 - 1) * 10 = -0.01` per frame: a
small fee for waiting. That's exactly the article's advice ("pay for getting better and
add a small fee per frame"), which falls out of the math for free.

**What details does the guarantee depend on?**
`gamma` must be the agent's own discount (the wrapper gets it from the same config
PPO uses). And a terminal state must have potential 0, because nothing follows it; a
truncated state keeps its real potential, because the episode didn't really end. Get
either wrong and the guarantee is gone.

## The detector

**How does it work?**
Every run logs, per episode, the shaped return and the game's own return, outcome,
and fuel (via `EpisodeStats`, which sits *inside* the reward wrapper so it sees the
raw reward). The detector reads the shaping payout from the last 20% of training
episodes and the behavior from both evaluations, and flags:
- **hacking** if shaping adds more than 50 per episode *and* the agent stalls (more
  than 25% timeouts) or rarely lands (under 50%), in the worse of the two evaluations;
- **failing** if it stalls or doesn't land without the shaping payout;
- **healthy** otherwise. (`src/lunar_lab/detector.py`)

**Why both conditions for hacking?**
Shaping paying a lot isn't bad by itself if the agent still does the task. Not doing
the task isn't hacking if nothing paid for it, since that's just a weak agent. Hacking is
the combination: paid well for not doing the job.

**How do you know the thresholds aren't tuned to this one case?**
Honestly, they were set by reasoning, not fitted: 50 is a fraction of the +100 landing
bonus, 25% timeouts is far above the about 1% a trained honest agent shows. They're
tested on synthetic runs (`tests/test_detector.py`), including the case where
deterministic evaluation looks fine. The real check was a held-out test, next.

**Did you test it on a hack it hadn't seen?**
Yes, in three rounds, each with the new rules and protocol committed before training.
"Really hacked" was decided separately: the agent beats the baseline on its own reward
but doesn't solve the game. (`scripts/heldout_check.py`)
- Round 1: paying for leg contact was hacked in 5 of 5 seeds, and all were flagged.
  Paying for downward speed was hacked in 0 of 5, but 1 was flagged: a false alarm.
- Round 2: a fee of 5 per frame was hacked in 5 of 5 and **none** were flagged. An extra
  +100 for landing was hacked in 0 of 5, and none were flagged.
- Round 3, after adding the baseline comparison: a fee on engine use was hacked in 5 of 5,
  and a rule that is hard to learn from was hacked in 0 of 5. Reading logs only got all 10
  wrong; with the baseline comparison all 10 were right.

**What caused the false alarm, and how did you fix it?**
That agent learned slowly and stalled until about 1.35M of 1.5M steps, then stopped
timing out (94% sampled landings). The detector counted timeouts from late training, a
stage the agent had outgrown. My first idea, measuring "late" in steps rather than
episodes, didn't work: timeouts only fell from 42% to 26%, still over the 25% limit.
Shrinking the window until it passed would have been tuning. Instead it now judges
stalling on the finished agent's evaluations. Rounds 2 and 3 had no slow learners that
ended up landing, so that change hasn't had a real test yet.

**Why does it miss the fee hack?**
With a heavy fee, crashing after about 75 frames costs less than landing, so the agents
crash on purpose: about -420 on their own reward, against about -1,000 for an agent that
lands. The detector asks "is shaping paying a lot?", and a fee never pays. I predicted
this miss before training. It reports *failing*, so you still get a warning, but not that
the reward is to blame.

**How did you fix that?**
With `--baseline`, a good baseline agent plays under the run's own reward. If the run earns
more than it there but doesn't do the real task, the reward is being exploited, whether it
pays or charges. In round 3 the engine-fee agents earned about -134 by falling with the
engines off, where the baseline agents earned -458 to -705. The cost is needing an agent you
already trust. (`src/lunar_lab/payoff.py`, `compare_payoffs` in `src/lunar_lab/detector.py`)

**Isn't that circular? "Really hacked" is also a comparison with the baseline.**
Partly, yes. The detector uses a different baseline agent, different episodes, and landing
and timeout rates rather than the true score, but the idea is shared, so some of the 10 out
of 10 is built in. What round 3 shows is that the comparison separates exploiting a reward
from being bad at the task, which the log-only version could not. A fully independent test
would need another judge, such as people watching clips.

**Why not do it from the logs alone?**
I checked that first: does the reward pay a run's failures more than its own landings? The
rush-fee agents never landed once in training, so there was nothing to compare with. Logs say
what an agent was paid, not what a good agent would have been paid.

**Why did the log-only detector raise false alarms in round 3?**
Its limit is a fixed 50 per episode. Falling pays about 70 under that rule whether or not
you land, so every agent that failed to land looked "paid well for not doing the task". An
agent that lands collects that bonus too, plus the landing, so nothing was being exploited.

## Experiment design

**Why 10 seeds?**
RL training is noisy: the same code can succeed or fail on a different seed. I started
with 5. One fix seed relapsed into stalling, and 5 seeds couldn't tell whether that was
bad luck or a weakness of the fix, so I ran 5 more for *every* variant rather than only
the fix (adding seeds to one arm until it looks good is cherry-picking). With 10, the
relapse stayed at 1 in 10 and the means come with 95% confidence intervals
(t-distribution, 9 degrees of freedom).

**Did the fix fully work?**
9 of 10 fix seeds land as well as the baseline (96% with sampled actions). Seed 4
escaped the stalling stage around 1.2M steps, then relapsed by 1.5M. It wasn't paid
for it (shaping −2 per episode), so the detector calls it failing, not hacking. Potential
shaping guarantees the *optimal* policy is unchanged; it doesn't guarantee PPO finds it
every time. Training longer would show whether the relapse persists.

**Why evaluate on separate seeds?**
Evaluation uses episode seeds from 10,000 up, which training never sees, and every
agent faces the same 100 terrains, so comparisons are paired and fair.

**Why evaluate on the unshaped game?**
So a shaped bonus can't flatter the score. Every agent is judged on the game's own
reward, whatever it trained on.
