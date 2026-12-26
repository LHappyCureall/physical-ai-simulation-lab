# V85–V88 · Can Franka change its mind before a collision?

[Interactive experiment](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html#recovery) · [Results](RECOVERY_RESULTS.md) · [Controller](../recovery_lab/planner.py) · [Reproduce](RECOVERY_REPRODUCE.md)

V84 crossed a 20 mm neighbor displacement limit in 24 of 108 trials. Fifteen crossings began on push two. Another 21 trials stopped before reaching the goal without crossing the limit. The [earlier study](BOUND_CONTROL.md) motivated two changes. Price the risk of the first committed push after probing, then keep a small set of contact alternatives available as the arm runs out of moves.

## Predict risk before push two

The [classifier](../recovery_lab/safety.py) learns from 1,280 executed second pushes across V60, V64, V68, V72, V76 and V80. All 210 second pushes in the V84 archive form a development holdout. Both arms of each layout stay together. Just before the second command, the planner sees the initial and current RGB-D estimates, measured response to the probe, estimated mass and friction, paddle motion, lever arm, sweep geometry and first-step displacements across five material hypotheses. Neither the executed suffix nor ground-truth poses are input features.

A ridge-regularized logistic fit uses 17 coefficients including the intercept. A positive label requires either neighbor to exceed 20 mm from its measured reset during the second stroke, including approach, descent, lift, parking and settling. We sample at 240 Hz. The [training log](../reference/recovery/risk/fit.json) records the source fingerprint, split counts and Brier scores. The reference constant is the training-set event rate.

| Second-push data | Examples | Breaches | Model Brier ↓ | Constant Brier ↓ |
|---|---:|---:|---:|---:|
| Historical fit | 1,280 | 81 | 0.0526 | 0.0593 |
| V84 holdout | 210 | 23 | 0.0822 | 0.0997 |

Flagging estimated probabilities above 0.20 caught eight breaches, missed 15 and flagged 11 compliant actions on V84. This is a limited warning signal. The classifier was trained on executed commands. Its estimates for competing proposals lack direct labels.

For a verified plan with probability $p$, V85 adds $\min(30,30p+55\max(0,p-0.20))$ mm to its cost on push two. This is a ranking penalty. The original five-hypothesis displacement veto still applies. The measured outcome always uses the full physical trace.

A [separate contact classifier](RECOVERY_LEARNING.md#second-push-contact) uses the same pre-dispatch features and a different label. The offline diagnostic detected 70 of 73 object contacts among V88's 105 second pushes, with six false alarms. Only six of the 73 contacts exceeded 20 mm. The online drift classifier raised one false alarm and missed all six breaches on these selected commands. Thresholds are 50% for the offline contact check and 20% for the online drift warning. Only the latter contributes to the primary ranking.

## Active contact and recovery

After the opening probe, the [search](../recovery_lab/search.py) generates six approach directions, three lateral offsets and two drive families. The first family aims for the goal with a cap based on the earliest predicted tile impact and remaining drift allowance. The second tries a partial push. The angular ordering favors the open side. A preliminary cost discourages predicted neighbor drift beyond 11 mm on this step.

On pushes three through five, the planner tests eleven directions over a wider arc and five offsets, including oblique contact. A shorter family offers drives of 7–16 mm. Each additional ray must clear the descent by at least 7 mm in the observed geometry. Near duplicates are removed. Up to five distinct strokes enter the shared search with at most three net additions when the pool is large. Cost corrections of at most 20 mm favor useful immediate progress and penalize handoffs that leave no credible final push. A proposal must survive the regular solver and feasibility checks before it can move the arm.

This preventive strategy operates while choosing a command. A second diagnostic below explicitly tries to restart a stopped plan. Neither approach can undo a displacement violation earlier in the trial.

## A second search after a stop

The [retry diagnostic](../recovery_lab/retry.py) takes every V88 primary decision that stopped with one or more unspent pushes because the geometry or physics checks produced no verified action. It excludes stops caused by reaching the goal, missing observations or observed excess drift. The decision to search again uses the recorded observations and plan status. Post-run scoring reports whether the physical prefix was still eligible for success.

We reconstruct the measured observation history and contact impulses. From 23 headings, seven offsets and four travel choices, a geometry screen retains up to 20 contacts. A one-step solve rechecks up to five finalists under the five material hypotheses. Dispatch requires predicted progress of at least 1 mm and geometric clearance of 6 mm, with an extra probability threshold of 0.20 on push two. A rejected retry counts as an attempt. Every issued command runs once in Isaac Sim from the restored joint and object state without visual correction. This isolates one additional stroke within the five-push allowance. Its cost and outcomes are excluded from the frozen benchmark and promotion decision.

The [single-push test](../reference/recovery/retry/results.json) found four commands in five searches. All four moved the target closer without a breach. None reached the goal. The P95 of the original stop decision plus the extra CPU search was **201.31 ms** over those five states. This small diagnostic cannot support a 100 ms deployment claim.

We then [restarted each issued action](../recovery_lab/resume.py) from the original stop again, this time allowing RGB-D servo feedback during the retry and V88 replanning for any remaining pushes. This experiment changes both visual feedback and the number of actions. Each restored state has an archived physics prefix, a fresh frame at the fork and the original five-push limit. The [continuation audit](../reference/recovery/resume/results.json) checks the prefix, the measured material settings, all live decisions and 25 servo updates. The table gives errors and neighbor displacement in millimeters.

| Layout | Next push | At stop | Single push | Closed-loop finish | Peak drift | Result |
|---|---:|---:|---:|---:|---:|---|
| Low 011 | 4 | 28.04 | 13.36 | 7.68 | 18.88 | Pass |
| Low 016 | 3 | 17.68 | 11.54 | 8.30 | 19.38 | Pass |
| High 003 | 2 | 92.33 | — | — | — | No verified action |
| High 023 | 2 | 106.31 | 93.44 | 16.25 | 2.51 | Budget exhausted |
| East 019 | 2 | 92.25 | 10.30 | 10.17 | 18.67 | Stopped again |

Both passes required another push after the retry. In Low 016 only 0.62 mm of drift margin remained. The two passes are observations on selected failures, collected after the main study. They do not change the original 52/108 result. An independent follow-up should reserve a short fallback before the main search reaches its deadline and test all starts again.

## Promotion

Two [policy updates](RECOVERY_LEARNING.md) use measured discounted returns. The training retention check can roll back an update before qualification. The separate [controller rules](../recovery_lab/criteria.py) were frozen before collecting qualification or independent results. They require all of the following.

1. On 12 fresh layouts with earlier target shapes, pass at least six and gain at least two over V46. Keep breaches no higher than V46 and all-call planning P95 below 100 ms.
2. Retain the final learned update. Pass at least 54 of 108 independent layouts and outperform V46 on that panel. Keep breaches no higher than V46 and P95 below 100 ms again.
3. Observe at least 30 complete four-step windows. Require the upper endpoint of the pooled 95% interval for mean rotation error to be strictly below 10°. We also report the four family means.

[Qualification](../reference/recovery/gate/results.json) yielded five passes and three breaches for each controller. P95 was 79.48 ms for V88 and 111.39 ms for V46. The required gain was absent. The [selection record](../reference/recovery/promotion.json) therefore retains **V46**. The [deployment launcher](../recovery_deploy.py) recomputes the qualification, checks the score reports against the frozen weights and compares the decision with its receipt. It falls back to V46 on a missing or mismatched receipt. This selection applies to this simulation launcher. No physical robot was connected.

The independent comparison is a further veto on promotion. If these outcomes are used for development, a new claim of generalization requires fresh layouts. A measured P95 is not a hard real-time deadline.
