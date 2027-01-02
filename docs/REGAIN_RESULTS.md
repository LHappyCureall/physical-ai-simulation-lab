# V176 · What did the robot gain from recovery planning?

[Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html) · [Protocol](REGAIN_CONTROL.md) · [Films](REGAIN_VIDEO.md) · [Summary](../reference/regain/scores/summary.json) · [Independent review bundle](../examples/v176-review.zip)

**V176 passed 53 of 108 layouts. It regained five passes relative to V172, tied V148, and missed all three project targets.** The [promotion decision](../reference/regain/promotion.json) keeps the repository default at V46. The provisional router chose V148 in all four scene families.

## Matched outcomes

Each layout starts with a common physical probe. A pass requires a final goal error of at most 10 mm and no neighbor excursion above 20 mm, including withdrawal and lift. There are at most five pushes. Results come from the same local Isaac Sim 6.2.0-rc.14 installation on an RTX 4090. These are new simulated layouts of benchmark shapes. Hardware transfer remains untested.

| Controller | Low | High | West | East | Joint passes | Breaches | Planning P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V148 | 14 | 7 | 11 | 21 | 53/108 (49.07%) | 9 | 75.36 ms |
| V172 | 12 | 6 | 9 | 21 | 48/108 (44.44%) | 15 | 76.90 ms |
| V176 | 14 | 7 | 11 | 21 | 53/108 (49.07%) | 9 | 83.65 ms |

* Against V172 all 48 previous passes survived, five failures became passes and six neighbor breaches disappeared. The scene-stratified bootstrap interval for the change in pass rate was +0.93 to +8.33 percentage points. Only five outcomes differed. The two-sided exact paired test gave p = 0.0625. A stable improvement needs more evidence.
* Against V148 five passes were gained and five lost. The gain interval was −5.56 to +5.56 percentage points. Two neighbor violations disappeared and two new ones occurred.
* Of 55 V176 failures, 25 missed sideways, 20 stopped short, one overshot and nine breached the neighbor constraint. Surpassing 75% needs 82 passes, or 29 more here.
* The median over 487 planning calls was 58.03 ms. P95 was 41.44, 87.71, 83.35, 85.59 and 81.95 ms for pushes one through five. The pooled P95 missed 80 ms by 3.65 ms. Timing includes approach checks, excludes rendering and feedback, and is specific to this run.

[All paired records](../reference/regain/scores/paired.json) · [Exact tests and action counts](../reference/regain/scores/effects.json) · [V148 outcome changes](../reference/regain/scores/changes.json)

## From a prediction to an executed contact

[V173](REGAIN_RUNOUT.md) observed 21 braking episodes. At onset the learned model predicted the settled XY position with 4.06 mm mean vector error. Holding the latest observation gave 13.32 mm and a sliding prior gave 4.27 mm. At the final exposure, holding position gave 0.087 mm and the model gave 0.093 mm. Most remaining information came from simply waiting for the target to settle.

Of 16 [final requests](../reference/regain/scores/runout.json), 11 reached another planning decision. Ten were confirmed by a new observation. All 20 short proposals entered the search. **None won the primary ranking.** The [lateral generator](REGAIN_SIDE.md) proposed 315 commands, added 293 and supplied 10 executed contacts. High 007 ended 5.30 mm from the goal with 11.64 mm peak drift. V172 ended 30.02 mm away and crossed the drift limit. Multiple components changed, so one example cannot isolate lateral control.

### Would giving the short push priority help?

This supplementary study was designed after inspecting candidate usage. Across the full-controller qualification, paired and ablation logs, only two starts had a newly added short proposal on the feasible, unblocked shortlist. Both were fourth pushes. We re-executed each through three pushes, checked the physical and sensor prefix, then either kept the original ranking or prioritized the lowest-cost admitted short push. The visual descent checks remained active. We reversed execution order on the second repetition and restored normal control after push four.

| Source | Original final error, two repeats | Short first, two repeats | Outcome |
|---|---|---|---|
| West 008, primary | 14.56 / 14.37 mm | 10.74 / 10.76 mm | Both missed twice |
| East 001, ablation | 4.51 / 4.08 mm | 5.60 / 4.44 mm | Both passed twice |

The priority rule executed the short command four times. It improved the final position in West but still missed 10 mm. In East the shorter push required a fifth stroke. All eight runs stayed within 20 mm. This small conditional study gives no reason to prefer the short push unconditionally. It adds no independent layouts and has no effect on training, promotion or the primary scores.

[Watch both cases](https://lhappycureall.github.io/physical-ai-simulation-lab/regain.html#priority) · [Priority mechanism](../tools/regain_priority.py) · [Eight physical records](../reference/regain/priority/audit.json)

## Learning, competition and ablation

The [branch archive](../reference/regain/branches/audit.json) contains 304 physical executions at 76 historical starts. Three learning rounds expanded replay memory from 159 to 175 to 189 starts including rehearsal. Only third-push choices have paired intervention labels. The other stages use observational returns. The [held-out comparison](../reference/regain/returns/fit.json) changed two of 36 assignments on 18 starts, passed 21 times with either policy and slightly reduced mean return. Estimated contact risk summed to 3.76 breaches over 72 held-out actions, while 12 occurred. Underestimated risk deserves particular attention.

On the new layouts, return pricing changed the winner 0, 4, 6 and 8 times on pushes two through five. The [third-push attribution test](../reference/regain/scores/impact.json) executed both prices twice on four changed starts. Both repetitions changed commands at each start. There were no gained or lost passes. The orientation surcharge alone changed no winning index when removed from the final recorded prices.

| Separate 12-layout panel | Passes | Breaches | P95 |
|---|---:|---:|---:|
| V176 | 8 | 1 | 79.04 ms |
| V176 repeat | 8 | 1 | 80.22 ms |
| V172 | 8 | 1 | 68.32 ms |
| Single-execution learning | 7 | 1 | 83.32 ms |
| No short proposals | 8 | 2 | 81.08 ms |
| V148 return pricing | 9 | 1 | 79.12 ms |
| No new lateral model | 8 | 2 | 79.24 ms |
| V171 rotation model | 7 | 2 | 76.01 ms |

The return ablation gained one pass. These small counts cannot establish a reliable effect. V176 and its [fresh repeats](../reference/regain/scores/twins.json) matched all 12 pass labels. None reproduced every physical sample exactly. The initial live images differed in every pair. Replaying the same saved inputs and acquiring new images test different properties.

## Four-step open-loop rotation

![Measured orientation errors and severe events](../reference/regain/spin.png)

Only 50 trials issued four commands after the probe. On the same complete paths, [V175](REGAIN_SPIN.md) reduced mean 3D rotation error from 13.84° to 13.31°. The 95% interval for the reduction was −0.40° to +1.53°. The mean's upper limit was 16.80°, 22 endpoints were under 10° and P95 was 35.72°. The five event-labeled endpoints worsened from 36.95° to 37.66°. [Five errors above 30°](../reference/regain/scores/tails.json) accounted for 29.85% of the summed error.

The uniform-weight training control averaged 13.62°. With one adaptive visual restart available, 29 of 50 trajectories refreshed and mean endpoint error fell to 7.73°. This [offline diagnostic](../reference/regain/uncertainty.json) uses later observations and does not count toward the open-loop target.

## Audit and next experiment

The [CUDA replay](../reference/regain/scores/replay.json) verified 480 trials with 2,169 decisions, 15,056 servo updates and 1,426 approach checks. The main evaluation covers 48 qualification runs, 324 independent runs, 96 ablation runs and 12 prospective deployments. The 304 training branches, 16 third-push attribution runs and eight supplementary recovery runs stay separate.

The next experiment should collect matched fourth- and fifth-push interventions, calibrate breach risk on repeated starts, and test whether predicted lateral progress persists through the final stroke. It should measure the second-push planning cost separately and retain the strict four-step endpoint with no intervening image.
