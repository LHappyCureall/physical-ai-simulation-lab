# V165–V168 · What happens after the next push?

[Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html) · [Protocol and reproduction](CARRY_CONTROL.md) · [Five films](CARRY_VIDEO.md) · [Independent measurements](../reference/carry/scores/summary.json) · [Offline review](../examples/v168-review.zip)

**Planning met the pooled latency target. The candidate did not improve task completion.** V168 passed 50/108 (46.30%) and V148 passed 53/108 (49.07%). The change was −2.78 percentage points, with a 95% paired bootstrap interval from −7.41 to +0.93 points. The controllers shared 49 passes and 54 misses. V168 gained one pass and lost four. We kept the reference in all four scenes.

We generated new layouts in the same four scene families used by V164. Each controller restarted from the same realized probe within a pair. A pass requires a final distance within 10 mm and a maximum neighbor displacement within 20 mm at every 240 Hz physics tick. The five actions include the probe. Comparisons to V164 on different seeds are not paired.

| Scene | V148 passes | V168 passes | V148 violations | V168 violations | V168 P95 |
|---|---:|---:|---:|---:|---:|
| Low | 9/27 | 8/27 | 2 | 4 | 82.44 ms |
| High | 15/27 | 14/27 | 1 | 1 | 63.05 ms |
| West | 11/27 | 10/27 | 5 | 5 | 60.06 ms |
| East | 18/27 | 18/27 | 4 | 4 | 62.50 ms |
| Pooled | 53/108 | 50/108 | 12 | 14 | 70.17 ms |

V168 had 27 lateral misses, 16 short pushes, one overshoot and 14 violations. Compared with V148 there were five fewer short pushes but six more lateral misses. [All five changes of pass flag](../reference/carry/scores/changes.json) first diverged in nominal commands at push three. None involved a V165 reranking of that decision. All five had extra RGB-D exposures on push two. This suggests a next experiment with paired second-push camera schedules, without attributing the changes to sampling alone.

## What did the policy learn?

[V165](CARRY_RETURNS.md) trained on the first, subsequent and terminal components of return using repeated physical assignments and historical rehearsal. All 304 [continuations](CARRY_BRANCHES.md) reproduced the pre-intervention history. Only the first training round passed retention. Its historical comparison fell from 20/36 to 18/36 passes and added two violations. Both losses came from East 021. Before the new panel we disallowed bonuses based solely on an inferred risk discount when predicted task return fails to improve. That guard rejected two candidates in the 108 new layouts. The historical regression also prevented automatic deployment.

### Did the new price change the outcome?

On 91 third pushes with competing targets, V165 changed nine nominal winners. We [reran each of these nine layouts twice](../reference/carry/scores/impact.json) with V168 and with its return adjustment disabled. The proposed change survived execution in all 18 pairs. The two policies agreed on every pass flag, with **8/18 passes each**. The learner had one neighbor violation and the control had none. Mean final distance was 15.97 mm with the learner and 14.62 mm without it. This comparison measures the effect of repricing on selected decisions. It covers nine distinct starting histories and cannot estimate performance on unseen layouts.

## Did the robot respond to visual feedback?

[V166](CARRY_AXES.md) issued additional requests on 31 strokes. Of 47 adjusted samples, 25 requested both forward and transverse motion. On [High 016](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=joint#film), Franka requested 3.0 mm forward and 1.2 mm left. Both controllers passed. The 12-layout compensation ablation below leaves considerable uncertainty about its net benefit.

[V167](CARRY_VISION.md) reconstructed 2,418 hidden body observations. Compared with holding the most recent visible estimate, [mean XY error](../reference/carry/scores/rebuild.json) fell from 1.247 to 0.653 mm and P95 from 7.611 to 2.715 mm. Mean attitude error fell from 1.134° to 0.888°. The visibility mask remains in force during an outage.

**Detection often came too late.** The [post-evaluation timing audit](../reference/carry/scores/alerts.json) compared the first hidden-neighbor warning to the first violation per trial. Among 14 violations, six trials had no alert and five first signaled after the threshold crossing. In two others the earlier warning was on a different stroke. Only [East 008](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=vision#film) signaled earlier on the same stroke. The guard estimated 18.08 mm at tick 956 and the simulator measured 19.24 mm. Displacement crossed 20 mm five ticks later, about 21 ms. The guard suppressed forward increments while the nominal motion continued. The timing audit describes the hidden-pose guard specifically. Other collision checks remained active.

## Rotation and observation timing

[Event memory](CARRY_SPIN.md) triggered 56 times and anticipated 45 of 53 events across 306 post-probe pushes. The controller acquired 432 additional images. The event is a target yaw change or V159 attitude error above 30°.

Only 45 V168 command sequences executed all four moves after the probe. V163 averaged 13.59° and V167 averaged **13.29°** on these matched forecasts. The 95% interval for the new mean was 8.96°–18.49°. The difference was uncertain. Median error was 7.46°, P95 was 57.50° and 27 endpoints were below 10°. [Seven errors above 30°](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#extremes) accounted for 56% of summed error.

An offline diagnostic allowed a single restart using an observation after push two, three or four. It triggered on 21 of the 45 sequences, improving 16 endpoints and worsening five. Mean error across all 45 fell to **7.99°**. Matching the frequency and timing distribution randomly within each scene gave 10.72°. The paired interval for the timing advantage was 0.16°–5.87°. Low 026, West 009 and West 026 still exceeded 30° without a trigger. This shorter forecast cannot satisfy the open-loop goal.

![Paired angular forecasts and observation restart analysis](../reference/carry/spin.png)

## Timing and ablations

V168 planning P95 was 70.17 ms across 477 calls. V148 reached 64.31 ms across 481 calls. The five V168 decision P95s were 38.55, 76.89, 75.50, 68.03 and 70.70 ms respectively. Ten individual calls reached or exceeded 80 ms. Low exceeded the budget at the scene level. Planning includes approach checks. Rendering, pose registration, servo computation and physical motion are separate.

| Variant on 12 additional layouts | Passes | Violations | Planning P95 |
|---|---:|---:|---:|
| V168 | 6 | 1 | 71.03 ms |
| Fresh V168 repeat | 6 | 0 | 67.57 ms |
| V164 | 6 | 1 | 69.27 ms |
| Single-run learner | 6 | 1 | 67.16 ms |
| No extra two-axis compensation | 5 | 0 | 62.79 ms |
| V148 return pricing | 5 | 1 | 69.67 ms |
| No occlusion feedback | 6 | 0 | 70.60 ms |
| V163 rotation and trigger | 6 | 0 | 67.43 ms |

Two fresh V168 executions agreed on 10/12 pass flags, with the largest endpoint difference at 10.87 mm. One-pass differences on this panel cannot establish a reliable benefit.

## Release decision

Qualification produced 14/24 passes and five violations compared with 15/24 and four violations for V148. The [router](../reference/carry/scores/routes.json) used V148 on all 12 single-controller checks and passed five. The [release decision](../reference/carry/promotion.json) keeps V46 as repository fallback. All results concern simulation with calibrated RGB-D sensors and known geometric pieces.

[CUDA replay](../reference/carry/scores/replay.json) verified the recorded inputs and recomputed decisions for 372 trials, including the qualification, independent, ablation and router panels. These covered 1,644 planning decisions, 1,063 approach updates and 10,811 servo updates over 901,939 physics ticks. Matching a recorded sensor stream checks the implementation. The twin ablation above measures variability with fresh sensor streams.

The priority for the next experiment is to test an earlier stopping decision on the nominal stroke itself. The data also motivate a second-push sampling control and focused testing on the three missed severe events. Reserve fresh layouts for the next independent panel.

Rebuild the additional timing table with `python -B -m tools.carry_timing`. The [offline review](../examples/v168-review.zip) runs with `python -I -S v168-review.zip --csv paired.csv` using only the standard library.
