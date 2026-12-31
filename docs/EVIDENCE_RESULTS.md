# V161–V164 · Does a better push work twice?

[Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html) · [Reproduction guide](EVIDENCE_CONTROL.md) · [Five recordings](EVIDENCE_VIDEO.md) · [Independent results](../reference/evidence/scores/summary.json) · [Offline review](../examples/v164-review.zip)

**V164 matched V148 on joint success and recorded three fewer neighbor violations.** Both passed 54 of 108 new layouts. They succeeded together 48 times and failed together 48 times. Six wins and six losses give a paired change of 0.0 percentage points with a bootstrap 95% interval of −6.48 to +6.48 points. The exact two-sided McNemar p-value is 1. The experiment does not establish a stable improvement.

A pass requires a target within 10 mm of its goal and neither neighbor moving more than 20 mm from reset at any physics tick. Each layout allows five strokes including a shared realized probe. All primary comparisons use the same two controllers, irrespective of the router. The scene combinations and initial conditions differ from V160. Compare controllers within each panel.

| Scene | V148 passes | V164 passes | V148 violations | V164 violations | V164 P95 |
|---|---:|---:|---:|---:|---:|
| Low | 9/27 | 9/27 | 6 | 4 | 78.47 ms |
| High | 12/27 | 13/27 | 3 | 2 | 67.77 ms |
| West | 16/27 | 13/27 | 1 | 2 | 84.26 ms |
| East | 17/27 | 19/27 | 4 | 3 | 72.00 ms |
| Pooled | 54/108 | 54/108 | 14 | 11 | 75.96 ms |

V164's 54 failures split into 23 lateral misses, 20 short pushes and 11 violations. The [changed layouts](../reference/evidence/scores/changes.json) include West 002 and West 006, where the third commands diverged, and West 011, where the logged nominal commands matched. Differences in measured motion can arise even with the same nominal push.

## Do the learned returns improve decisions?

[V161](EVIDENCE_BRANCHES.md) repeated both actions on 83 historical layouts, producing 332 trajectories. [V162](EVIDENCE_RETURNS.md) kept the second of three offline policy updates after the last round failed retention. The 19 behavioral holdout layouts contributed 38 paired executions. The retained choices and original choices each passed 30. These historical continuations support training and diagnosis only.

The learned term repriced 166 of 306 feasible commands at 95 reviewed third decisions and changed the winner at 16 starts. Every change survived the original approach. The [physical attribution audit](../reference/evidence/scores/impact.json) confirmed different commands twice at each start, using 64 additional runs. Removing the new return term kept all other V164 components active.

| Shared start | V164 final distance, two runs | With V148 pricing | Effect of the update |
|---|---:|---:|---|
| [West 002](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?replay=west-2#impact) | 6.53 / 3.00 mm | 26.17 / 26.86 mm | Two lateral misses recovered |
| [West 006](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?replay=west-6#impact) | 16.58 / 16.44 mm | 8.92 / 9.33 mm | Two passes lost to under-pushing |

At the other 14 starts the repeated outcomes matched between the arms. The local comparison found one reproducible win and one reproducible loss. West 002 also illustrates the limit of that comparison. In the original complete-controller trial V148 passed and V164 failed. The controls differ between studies, and even a V164 rerun can produce a different result under fresh camera observations. None of these extra runs enters the primary pass count.

The contact head predicted 6.64 violations among 74 eligible issued target actions with no previous breach. Four occurred. Eleven selected actions were restricted from earning a new bonus. On the 23 actions with high estimated friction, 1.54 violations were predicted and none occurred. This subset cannot establish recall on high-friction breaches.

## How often did the camera help?

[V163](EVIDENCE_SPIN.md) requested extra frames on 57 of 325 post-probe pushes. It anticipated 44 of 47 turns or baseline forecast errors exceeding 30°, with 13 false alarms and three missed events. The [live controller](../reference/evidence/uncertainty.json) consumed 428 additional frames among 3,503 servo exposures. On identical images, [recursive filtering](../reference/evidence/scores/sensing.json) reduced visible servo XY error from 0.296 to 0.156 mm on average. The 12-layout cadence ablation below is too small to isolate a reliable success gain.

**The four-step open-loop target remains unmet.** On the 54 complete post-probe sequences from V164 runs, V159 averaged 13.82° and V163 averaged 13.77°. The new mean's 95% interval was 10.51°–17.43°. The median was 9.56° and 29 sequences finished below 10°. Four errors over 30° accounted for 24.6% of total error. [West 023](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?layout=west-23&push=2#trials) reached 63.81°.

An offline restart using a later observation on 34 of the 54 sequences reduced the overall mean to 8.58°. Matching the restart frequency and timing distribution within each scene at random gave 8.96°. The 95% interval for the learned timing advantage was −1.58° to +2.21°. The evidence supports using the newer observations. The advantage of this particular timing rule remains uncertain.

![Recorded prediction errors and the effect of an optional later observation](../reference/evidence/spin.png)

## Timing and ablations

The pooled planning P95 was 75.96 ms across 487 calls, versus V148's 73.32 ms across 492. For the five decisions the V164 P95 values were 42.67, 91.47, 83.52, 71.63 and 69.90 ms. The second and third decisions exceeded the 80 ms target. These times include approach decisions and exclude rendering, registration, physical execution and servo feedback.

| Variant on the same 12 additional layouts | Passes | Violations | P95 in ms |
|---|---:|---:|---:|
| V164 | 7 | 2 | 74.02 |
| Fresh V164 repeat | 7 | 1 | 73.24 |
| V160 | 7 | 1 | 76.42 |
| Without the new contact risk | 7 | 1 | 72.59 |
| Fixed joint correction mode | 7 | 1 | 77.81 |
| V148 return pricing | 7 | 1 | 71.15 |
| No extra camera exposures | 6 | 1 | 75.72 |
| V159 rotation and original cadence | 7 | 2 | 74.97 |

[Repeated runs](../reference/evidence/scores/twins.json) agreed on all 12 pass flags. None reproduced the entire physical trace exactly with new images. The largest endpoint difference was 11.04 mm. The full controller's extra violation count was itself sensitive to replication.

## Release decision

V164 passed 12 of 24 qualification layouts versus 13 for V148, with three violations versus two and P95 of 88.90 ms. No scene qualified. The [prospective router](../reference/evidence/scores/routes.json) stayed with V148 and passed 6 of 12 additional single-controller layouts. The [promotion decision](../reference/evidence/promotion.json) keeps V46 as the repository fallback. V164 remains a research challenger.

The [CUDA replay](../reference/evidence/scores/replay.json) regenerated 1,675 decisions, 1,124 approach checks and 11,329 servo updates on 372 formal trials spanning 938,312 physics ticks. This verifies controller behavior given recorded observations. Fresh physical runs also include camera and contact variability. The separate training and attribution panels have their own prefix checks.

The next test should isolate West lateral misses, shorten the second and third planning calls and repeat high-risk contact changes before any new policy takes control. Reserve new qualification and evaluation layouts for that test. These simulations use calibrated cameras and known geometric pieces. They do not establish performance on hardware.
