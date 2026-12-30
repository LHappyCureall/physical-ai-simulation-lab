# V148 · Replaying contact and steering a push

[Interactive trials](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html) · [Five films](REPEAT_VIDEO.md) · [Protocol](REPEAT_CONTROL.md) · [Offline review](../examples/v148-review.zip)

**Franka passed 79 of 108 new layouts (73.15%) with V148 and 75 (69.44%) with V144.** V148 gained five passes and lost one. Planning P95 was 67.66 ms. Mean four-step rotation error was 16.02°. Only planning met its target. The [release check](../reference/repeat/promotion.json) keeps V46 as default.

## Can the same push be repeated?

All 36 [fixed-command repeats](REPEAT_RESET.md) reproduced the uninterrupted second stroke exactly after rebuilding the scene and reissuing the probe. Simply writing the checkpoint after a cold reset made the repeats identical to each other, but their largest difference from continuous execution reached 13.84 mm.

For the independent controller comparison, each arm started after a verified replay of its own layout's shared probe. We checked the 240 Hz state history, tool path, joint positions, contact impulses and ten groups of state and configuration values before continuing. Later camera exposures were acquired afresh. These are new layouts of known pieces in Isaac Sim 6.2 with CPU PhysX and CUDA planning on an RTX 4090. No hardware-robot trials are included.

## Paired outcomes

A pass requires a goal error of at most 10 mm and at most 20 mm displacement for each neighbor at every tick, including withdrawal and lift. Five actions include the probe.

| Scene | V144 passes | V148 passes | Gained | Lost | Breaches V144 → V148 | Planning P95 V144 → V148 |
|---|---:|---:|---:|---:|---:|---:|
| Low | 16/27 | 17/27 | 1 | 0 | 2 → 3 | 71.27 → 69.35 ms |
| High | 21/27 | 22/27 | 2 | 1 | 1 → 0 | 73.84 → 68.14 ms |
| West | 19/27 | 21/27 | 2 | 0 | 2 → 1 | 70.99 → 66.58 ms |
| East | 19/27 | 19/27 | 0 | 0 | 3 → 3 | 70.94 → 65.44 ms |
| **All** | **75/108** | **79/108** | **5** | **1** | **8 → 7** | **72.01 → 67.66 ms** |

The same 74 layouts passed with both policies and 28 failed with both. The difference was +3.70 percentage points. The 95% paired bootstrap interval was [0.00, +8.33] points, using 5,000 resamples of 27 whole layouts per scene with seed 15137. The exact two-sided McNemar test on five gains and one loss gives *p* = 0.219. The data are consistent with no net improvement. V148 would need three more successes to exceed 75%. The V144 comparator was rerun on this panel. Its previous 71/108 score came from other layouts.

On the [12 qualification layouts](../reference/repeat/scores/gate.json), V148 passed nine and V144 passed eight. Each breached once. P95 was 67.22 and 81.12 ms respectively. These starts are separate from the paired results and controls.

## What actually changed?

* **Steering.** [V146 corrections](REPEAT_LATERAL.md) changed 21 pushes across 17 layouts. Mean absolute final cross-track error relative to the initial goal direction fell from 7.25 to 6.64 mm. Among failures that respected the drift limit, lateral misses fell from 16 to 11, shortfalls rose from 8 to 10 and overshoots stayed at one. None of the five newly passing layouts had an additional lateral correction.
* **Braking.** The [V147 warning](REPEAT_EARLY.md) fired on 28 strokes and added a measurable trim on 12. The previous guard can already be braking, or an earlier request can be shorter. On [West 003](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?layout=west-3&push=2#trials) it acted during the second push. The final error was 8.61 mm versus 18.65 mm. Only this gain had an incremental early trim.
* **Multi-step returns.** The [offline policy](REPEAT_POLICY.md) learned from 48 matched branch executions and 134 additional historical executions. Removing its new price on each recorded feasible list changed five of 289 proposed first contacts before the descent check. That comparison holds the candidate set fixed. It cannot measure the outcome of taking the alternative.
* **GPU search.** Of 290 recorded adaptive screens, 56 used three material responses and 47 capped further expansion. The rest retained the wider screen or the deeper search as needed. Final verification still tests five material hypotheses. The second-decision P95 fell from 77.10 to 70.70 ms. Across all 471 V148 calls four took at least 80 ms. Timing includes stops and approach checks and excludes image processing, rendering, motion and resetting the simulator.

The clearest [gained pass](../reference/repeat/film-gain.mp4) and [lost pass](../reference/repeat/film-loss.mp4) occurred without either added servo change. The trial compares entire controllers. We cannot attribute four extra passes to any one component.

## What happens when one component is removed?

Each row reuses the same 12 additional layouts. Each scene contributes three.

| Controller | Passes | Breaches | P95 |
|---|---:|---:|---:|
| Full V148 | 8 | 2 | 63.55 ms |
| Same controller, fresh feedback | 8 | 2 | 64.07 ms |
| No extra lateral control | 7 | 2 | 71.74 ms |
| No early brake | 7 | 2 | 72.97 ms |
| V143 return price | 8 | 2 | 67.44 ms |
| V144 search budget | 9 | 1 | 72.43 ms |
| V142 rotation model | 8 | 1 | 64.31 ms |

The two apparent gains from keeping lateral control and early braking both came from East 002. A lateral correction fired there, but no extra early trim did. West 001 passed with the old search and failed with the new one. The broader search deserves further testing before reducing the budget again.

**All 12 repeat pairs agreed on pass or fail. None matched exactly on the full physical trajectory.** In every pair, the first recorded sensor mismatch occurred no later than the first command difference, which preceded measurable physical divergence. Median distance between the two final target centers was 0.876 mm and the maximum was 2.575 mm. For [Low 000](../reference/repeat/ablate/low/full-000.json), probe replay ended at tick 641. An image and registered pose first differed at 841, the requested servo offset at 949 and measured motion at 950. The nominal second command matched. See the [12 event timelines](../reference/repeat/scores/twins.json). Small feedback differences limit causal interpretation of individual outcomes. A useful next control would hold the rendered observation sequence fixed while replaying the policy.

## Four-step orientation

Both predictors start from the same measured RGB-D pose and forecast the same executed V148 commands without future visual updates. Only layouts reaching the fifth push provide four post-probe commands. Each row includes all eligible windows at that horizon.

| Horizon | Windows | V142 mean | V148 mean |
|---|---:|---:|---:|
| 1 | 289 | 6.92° | 6.77° |
| 2 | 182 | 10.58° | 10.35° |
| 3 | 92 | 13.11° | 12.73° |
| 4 | 34 | 16.51° | 16.02° |

![Matched rotation estimates, reversal and calibration checks](../reference/repeat/spin.png)

Of the 34 complete sequences, 23 ended below 10°. Median error was 7.32°, P95 was 69.54° and the 95% interval for the mean was [8.88°, 24.45°]. The mean reduction was 0.49° [−0.39°, +1.36°]. In the separate 37 windows executed by V144, mean error moved from 20.69° to 20.72°.

**Five errors over 30° account for 61.2% of the summed four-step error.** All five targets stayed within 0.024° of upright throughout execution. The model expected 4.98 such errors overall but only 1.53 among eight High sequences, where three occurred. On [West 006](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html?layout=west-6&push=2#trials), errors grew from 30.75° to 72.40°, 88.83° and 108.39°. The four-step risk estimate was 6.1%. See the [ranked records](../reference/repeat/scores/tails.json) and [model notes](REPEAT_SPIN.md).

Refreshing RGB-D before push three reduced the mean error at the same final endpoints to 7.04°. This leaves only three future commands. It cannot count toward the four-step gate. The next target is predicting severe in-plane turns before the second push and separately measuring how much a fresh view can recover.

## Recount without Isaac Sim

Download [v148-review.zip](../examples/v148-review.zip) and run it directly with Python 3.10 or later. The CSV destination must be unused. A second command changes only the scoring tolerance. It does not rerun a controller.

```bash
python -I -S v148-review.zip --csv v148-pairs.csv
python -I -S v148-review.zip --goal-mm 8
```

The archive recomputes distances, paired counts and pooled P95 from a compact table. SHA-256 is `d31a632a013e9a670d0221f24964a02e41217393e0a1c39071b95c8134183821`. The [GPU replay](../reference/repeat/scores/replay.json) checked 1,316 plans, 818 approach decisions, 7,922 servo adjustments and 4,881 auxiliary images across 300 physical runs. Use the [reproduction guide](REPEAT_CONTROL.md) to process raw recordings and verify the decisions. [Paired data](../reference/repeat/scores/paired.json) · [Controls](../reference/repeat/scores/ablate.json) · [Decision replay](../reference/repeat/scores/replay.json) · [Forecasts](../reference/repeat/rollout.json) · [Summary](../reference/repeat/scores/summary.json)
