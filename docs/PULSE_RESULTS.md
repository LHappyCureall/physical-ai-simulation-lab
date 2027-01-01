# V169–V172 · When should Franka brake?

[Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html) · [Protocol](PULSE_CONTROL.md) · [Recordings](PULSE_VIDEO.md) · [Paired measurements](../reference/pulse/scores/paired.json) · [Offline review](../examples/v172-review.zip)

**V172 met the planning target on the independent panel. It did not improve completion or four-step rotation.** All three controllers started from the same probe in each of 108 new layouts. A pass requires reaching within 10 mm of the goal and keeping every neighbor within 20 mm of its starting position throughout all five pushes, including the probe, lift and withdrawal. The controller remains experimental.

| Controller | Joint passes | Violations | Calls | Planning P95 |
|---|---:|---:|---:|---:|
| V148 | 60/108 (55.56%) | 8 | 482 | 63.31 ms |
| V168 | 59/108 (54.63%) | 14 | 470 | 68.63 ms |
| V172 | 59/108 (54.63%) | 8 | 476 | 65.63 ms |

V172 gained two passes and lost three against V148. The paired difference was −0.93 percentage points with a 95% bootstrap interval of −4.63 to +2.78. Against V168, V172 gained two and lost two, with an interval of −3.70 to +3.70 points. The exact two-sided McNemar p-value for each comparison was 1.0. Each controller ran first nine times per scene.

| Scene | V148 passes | V168 passes | V172 passes | Breaches V148 / V168 / V172 | V172 P95 |
|---|---:|---:|---:|---:|---:|
| Low | 8/27 | 7/27 | 7/27 | 3 / 3 / 2 | 71.19 ms |
| High | 11/27 | 10/27 | 11/27 | 1 / 3 / 0 | 60.47 ms |
| West | 22/27 | 22/27 | 21/27 | 1 / 3 / 2 | 61.18 ms |
| East | 19/27 | 20/27 | 20/27 | 3 / 5 / 4 | 60.90 ms |

Three V172 calls reached or exceeded 80 ms. P95 by decision was 35.69, 67.26, 70.67, 62.36 and 59.18 ms. Planning includes approach checks. Rendering, registration, servo feedback and motion are separate. The 24-layout qualification panel recorded 80.56 ms, so the budget result did not hold on every panel.

## Why did six fewer violations yield no net passes?

[Compared with V168](../reference/pulse/scores/effects.json), six layouts avoided a violation and none acquired a new one. Only High 022 became a pass. Low 001, High 003, High 016 and East 019 ended with lateral misses. West 026 finished short. Low 020 also gained a pass, while Low 018 and West 015 lost theirs. Overall V172 recorded 22 short pushes, 19 lateral misses and eight breaches. V168 recorded 24 short pushes, 11 lateral misses and 14 breaches.

Only Low 001 among those six avoided violations actually activated the speed cap. A full-policy comparison includes camera timing, contact selection, feedback and natural variation. Attributing all six to braking would overstate the evidence.

### V169 · Limit the nominal path

In [16 matched historical interventions](PULSE_STOP.md), both arms used the same recorded feedback. Stopping forward travel over four physics ticks reduced violations from 11 to seven. Mean distance to goal increased from 19.35 to 23.75 mm. In the new independent panel [the cap](../reference/pulse/scores/stops.json) activated on 17 trials. Four of the eight first violations had an earlier latch on that stroke. Median lead on those four was 20.83 ms. Only one removed over 1 mm of command before crossing.

[Watch East 010](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=brake#film) to see a speed cap and a successful recovery. [Low 003](https://lhappycureall.github.io/physical-ai-simulation-lab/pulse.html?film=loss#film) shows a planner stop.

### V170 · Move existing images earlier

The [48 paired historical second pushes](PULSE_CLOCK.md) each kept their exposure budget. Mean wait for the first image after contact fell from 32.73 to 5.99 ms. The endpoint did not improve. On 47 new triggered second pushes the controller moved 92 frames. At the observed contact times, a midpoint schedule would have waited 32.62 ms on average. The actual schedule waited 6.38 ms. That timing comparison alone cannot predict alternative motion.

### V171 · Detect severe turns and measure forecast quality

Across 307 executed post-probe pushes the [adaptive trigger](../reference/pulse/uncertainty.json) anticipated 42 of 46 extreme events with 66 requests, adding 539 frames. A fixed threshold would have captured 39 with 50 requests. A retrospective comparison at the same 66-request budget captured 40 by ranking the event probabilities alone. The small difference merits replication.

Only 46 V172 sequences executed all four moves after the probe. [Four-step SO(3) error](../reference/pulse/rollout.json) on these commands rose from 11.44° with V167 to **12.94° with V171**. The interval for improvement spans −3.47° to +0.47°. The new mean has a 95% interval of 9.11° to 17.72°. Median error was 7.41°, P95 was 36.94°, and 29 endpoints fell below 10°. Five errors over 30° accounted for 40% of the total.

An offline observation restart triggered on 28 of 46 sequences, improving 22 endpoints and worsening six. The mean across all 46 was 7.15°. Random restarts matched by scene and timing averaged 7.81°. The interval for the timing advantage spans −1.13° to +2.41°. Low 001 and Low 022 still exceeded 30° without a trigger. A forecast restarted with a later observation cannot satisfy the open-loop goal.

![Rotation error and visual restart diagnostic](../reference/pulse/spin.png)

### V172 · Require evidence before replacing an action

[Historical training](PULSE_RETURNS.md) used the accepted pairs from [272 physical continuations](PULSE_BRANCHES.md). On 15 held-out starts, both choices passed 20 of 30 executions. The selected policy made no switches on calibration and its worse-repeat gain was negative on average on holdout. This failed the historical deployment gate. All four scenes kept V148 for prospective routing. Qualification produced 11/24 passes and two breaches for each arm. The [single-controller check](../reference/pulse/scores/routes.json) passed 2/12 different layouts.

The [price audit](../reference/pulse/scores/impact.json) found 16 price changes among 302 candidate costs and one changed choice in 94 third decisions. On High 016 both repetitions executed distinct commands. The learned action finished 30.73 and 30.88 mm from the goal. Removing its return adjustment gave 31.54 and 31.50 mm. All four runs missed laterally. One changed start is insufficient to establish reliable learning.

## Component checks on 12 other layouts

| Configuration | Passes | Breaches | Planning P95 |
|---|---:|---:|---:|
| V172 | 5 | 0 | 65.58 ms |
| Fresh repeat | 5 | 0 | 63.82 ms |
| V168 | 5 | 1 | 56.57 ms |
| Single-run learner | 5 | 0 | 64.19 ms |
| Without active braking | 6 | 2 | 58.18 ms |
| V148 pricing | 5 | 0 | 59.02 ms |
| Midpoint images | 5 | 0 | 56.69 ms |
| V167 rotation and trigger | 5 | 0 | 58.99 ms |

Both V172 runs agreed on all 12 pass flags, although no complete physical trajectories matched. The largest endpoint change was 16.84 mm. Removing the brake gained one pass and introduced two violations. These samples are too small to establish a stable advantage.

## Decision and reproduction

The [promotion checks](../reference/pulse/promotion.json) kept V46 as the repository fallback. These are calibrated Isaac Sim experiments on new arrangements of familiar tabletop pieces. Performance on hardware or unseen object families remains untested.

[CUDA replay](../reference/pulse/scores/replay.json) recomputed 2,143 plans, 1,407 approach checks and 14,648 servo updates from the recorded sensor streams across all 480 formal executions. This validates decisions on recorded inputs. Separate twin runs measure variation after resetting and capturing new images.

For an independent recount run `python -I -S examples/v172-review.zip --csv paired.csv`. The package uses only the standard library. It recomputes success and timing from exported measurements, with open-loop angles supplied by the rollout audit. See the [full reproduction protocol](PULSE_CONTROL.md) for simulation and model fitting.

The next experiment should isolate recovery after a capped push and target lateral misses under a fixed set of command sequences. New data should stay separate from these 108 layouts.
