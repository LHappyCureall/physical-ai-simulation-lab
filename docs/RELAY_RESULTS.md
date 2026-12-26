# V92 · Franka reached more goals by push four and fewer by push five

[Interactive trials](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#trials) · [Films](RELAY_VIDEO.md) · [Controller](RELAY_CONTROL.md) · [Summary](../reference/relay/scores/summary.json) · [Recount](#recount-inspect-or-recompute)

**V92 passed 67 of 108 layouts (62.0%). V46 passed 73 (67.6%).** V92 led by one pass after four pushes. Its fifth push added six passes, while V46 added thirteen. Both stayed under the 100 ms planning budget at the 95th percentile. V92 exceeded the neighbor displacement limit more often, and its four-step mean orientation error reached 16.10°. **V46 remains the default in simulation.**

The [matched trials](../reference/relay/scores/paired.json) yielded 61 joint passes under both controllers and 29 failures under both. V92 gained six passes and lost twelve. The difference was −5.56 percentage points, with a paired 95% interval of −12.96 to +1.85 points and exact two-sided McNemar *p* = 0.238. This sample leaves the direction of the underlying difference uncertain.

| Primary measure | V46 | V92 |
|---|---:|---:|
| Joint pass rate, Wilson interval | 67.6% [58.3, 75.7] | 62.0% [52.6, 70.6] |
| Exceeded 20 mm | 14 | 18 |
| Stopped early within drift limit and missed | 2 | 3 |
| Used all five pushes within drift limit and missed | 19 | 20 |
| Planner calls | 469 | 464 |
| Median time | 33.20 ms | 36.97 ms |
| P95, bootstrap interval | 79.64 ms [75.03, 84.02] | 91.42 ms [85.41, 95.98] |
| Calls ≥100 ms | 3 | 10 |
| Slowest call | 151.35 ms | 154.32 ms |

![Pass rates, last two pushes by scene, ablations and the distribution of online planning time](../reference/relay/franka.png)

Panel A marks the 67-pass minimum. Promotion also requires beating V46 on this test. In panel B, “Rescued” counts placements first completed on push five, irrespective of planner retries. V92 lost three net passes in West, two in East and one in High. Low was tied. Each family contributed 27 independent starts.

**The timing target applies to all calls pooled together.** That includes the opening probe, 277 accepted searches, two rejected searches and 77 early stops for V92. The timer includes ranking and any retry inside a call. Camera acquisition and robot motion are outside it. V92's P95 exceeded V46's by 11.78 ms [6.81, 16.01]. The V92 P95 for searches on push two was 100.14 ms over 108 calls. On push five it was 101.53 ms over 31 searches. Those stages individually missed 100 ms.

## What made the final placement difficult?

Of 30 V92 trials still within drift limits and outside the goal after push four, 28 executed a fifth push. Only **seven** had a reviewed trajectory forecast to reach the goal. Five of those succeeded. Among the remaining 23, only one succeeded. V46 found such a trajectory on 14 of its 36 pending trials and converted 12. Both controllers were pending on 23 common layouts, with four eventual V92 passes and seven V46 passes. The states they reached could differ on the same layout.

The clearest failure pattern was **sideways error**. Among 20 V92 trials that used all five pushes and missed without a breach, 19 finished more than 10 mm to the side of the line from the starting center to the goal. Five fell short by more than 10 mm along that line, including four that also missed sideways. The table conditions on eventual failure and cannot measure how often a lateral offset causes failure.

| Final safe misses after five pushes | After 1 | After 2 | After 3 | After 4 | After 5 |
|---|---:|---:|---:|---:|---:|
| V46 with lateral error >10 mm, out of 19 | 1 | 13 | 18 | 19 | 19 |
| V92 with lateral error >10 mm, out of 20 | 2 | 16 | 19 | 19 | 19 |
| V92 median absolute lateral error, mm | 3.10 | 21.94 | 24.17 | 19.01 | 13.49 |

A useful next test would restore states immediately after push two and compare a lateral correction with the current action at the same remaining budget. Measure whether that change leaves more feasible final pushes and whether it increases neighbor drift.

## Which costs actually changed a command?

On the 277 post-probe decisions that issued a command, we kept the current RGB-D state and feasible candidates fixed. For each row we subtracted the indicated term and selected the minimum again. Some queues share their first command. Effects can overlap across rows.

| Fixed-pool change | Different queue | Different first command | Layouts with a different command |
|---|---:|---:|---:|
| Remove all four new costs | 30 | 27 | 22 |
| Remove second-push risk | 4 | 4 | 4 |
| Remove rotation cost | 21 | 19 | 15 |
| Remove fourth-push handoff | 1 | 1 | 1 |
| Remove learned return | 6 | 5 | 5 |

The fallback search ran seven times after the original planner rejected every option. Four retries issued a command. None of these seven layouts passed and one exceeded the drift limit. Two calls took at least 100 ms. The first searches added 44,160 simulated solver ticks before the retries.

**Why the paired gains need a closer look.** In 16 of the 18 pairs with different outcomes, V92 never changed an immediate command through reranking or an issued fallback. These included all six gains. In both other pairs the intervention came after the controllers had already issued materially different commands. The inspector's two “Different outcomes” filters expose these groups. A separate [simulator restart experiment](RELAY_CONTROL.md#restoring-a-decision) compares commands at the same decision.

For this descriptive check, `first_mm_or_tick` marks the first push with a start or end position differing by at least 1 mm, duration differing by at least one physics tick, or only one controller issuing a command. The CSV also retains `first_difference` at an absolute tolerance of 10⁻⁷ in each recorded component. The common opening policy already gave different commands under that tighter check on 70 pairs. Median opening endpoint difference was 0.004 mm and the maximum was 8.98 mm on West 018. Neither arm passed that layout.

## Detecting drift on push two

Both arms executed a second push on all 108 layouts. V92 recorded object contact on 75, of which 67 remained within the displacement limit. The [V89 risk model](RELAY_CONTROL.md#v89--contact-and-consequences) predicted 6.11% average breach risk on the selected V92 actions. The measured rate was 7.41%. At a diagnostic warning threshold of 20%, it identified only two of eight breaches and raised six false alarms. Three of the eight first crossings happened while lifting the paddle.

![Second-push predicted risk against observed peak displacement for each policy](../reference/relay/risk.png)

The V85 and V89 breach Brier scores on the same V92 actions were 0.06420 and 0.06395. Lower is better. The reduction was 0.00025 [−0.00158, +0.00244]. On the V46 actions scored offline, the reduction was −0.00017 [−0.00200, +0.00209]. Neither comparison gives clear evidence of a better risk estimate. The ranking cost varies continuously with risk and drift. The warning threshold only defines a reporting category.

## Independent ablations

The [ablation panel](../reference/relay/scores/ablate.json) used 12 other layouts, three per family. Each of the six controllers ran its own closed-loop trial on every layout, including fresh observations, contact dynamics and visual corrections. The last two columns give the number of discordant pairs in either direction against V92.

| Controller | Passes / 12 | Breaches | P95 | Variant only passed | V92 only passed |
|---|---:|---:|---:|---:|---:|
| V92 | 9 | 2 | 87.56 ms | — | — |
| Without second-push risk | 9 | 0 | 87.86 ms | 1 | 1 |
| Without rotation cost | 11 | 0 | 76.21 ms | 2 | 0 |
| Without handoff | 10 | 1 | 83.91 ms | 1 | 0 |
| Without learned return | 10 | 0 | 77.90 ms | 1 | 0 |
| Without fallback | 8 | 2 | 87.34 ms | 0 | 1 |

Disabling the rotation cost gave the highest success count and lowest P95 on these 12 layouts. Only two outcomes changed against V92. That warrants testing on a larger independent panel before selecting a controller.

## Rotation on the same executed actions

The [forecast replay](../reference/relay/rollout.json) starts each window with one RGB-D observation. The two models use the same nominal trajectory with the same learned response correction. We supply the commands recorded in closed loop and withhold subsequent observations. The test therefore measures open-loop prediction conditional on those commands. Of 277 starting points, 18 retained the original planned sequence for at least two commands. No window retained it for three.

| Horizon | All windows | V90 mean on all | V86 on 29 complete windows | V90 on the same 29 | V86 minus V90, paired interval |
|---|---:|---:|---:|---:|---:|
| 1 | 277 | 6.31° | 11.53° | 11.22° | +0.31° [+0.10, +0.53] |
| 2 | 169 | 9.79° | 14.69° | 14.21° | +0.48° [−0.12, +1.08] |
| 3 | 81 | 13.63° | 17.49° | 17.73° | −0.24° [−1.25, +0.78] |
| 4 | 29 | 16.10° | 16.91° | 16.10° | +0.81° [−0.63, +2.23] |

**Only 29 layouts completed four post-probe pushes.** The V90 mean SO(3) error was 16.10° [9.85°, 23.86°]. Its median was 7.53° and P95 was 61.43°. Eighteen individual windows finished below 10°. Both the minimum count and confidence requirement failed. The same 29 windows had 8.48 mm mean XY error for each model.

On the 28 windows with target-neighbor contact on at least two distinct pushes, four-step mean orientation error changed from 16.90° to 16.23°. The paired reduction was 0.68° [−0.79, +2.13]. The [rotation study](RELAY_WORLD.md) examines signed momentum and reversal events. West and East contributed 20 of the 29 complete sequences. The forecast verifier ran 33,360 ticks without an unconverged or fallback step.

![Target SO(3) error with all starting points and with the 29 complete four-push windows held fixed](../reference/relay/rollout.png)

## Recount, inspect or recompute

The [sensor replay](../reference/relay/scores/replay.json) verified **288 executions**, covering 216 primary trials and 72 ablations. It reconstructed 1,247 planner decisions and 1,953 visual updates from RGB-D observations and hand impulses. The [source manifest](../reference/relay/scores/sources.json) binds the results to recordings of 1,042 pushes and 656,027 physics ticks. Qualification and the simulator restart experiments are separate.

Download the [portable review](../examples/v92-review.zip) and run these commands with Python 3.10 or newer. The second writes a **new** CSV with one row per matched layout.

```sh
python -S examples/v92-review.zip
python -S examples/v92-review.zip --csv v92-pairs.csv
```

Extract `inspect.html` and open it locally to compare target paths, neighbor drift and commands push by push. The [viewer](../reference/relay/inspect.html) can filter by measured outcomes, a second-push breach, a cost that changed the selected command or an attempted fallback. The orange line follows the original planned target centers. V90 affects the ranking of verified commands and leaves the displayed path unchanged.

The portable check uses only the standard library. It recounts trial outcomes, timing, paired gains and losses, feasible winners and forecast errors from the released tables. It checks per-family replay counts. To reconstruct intervals, verify the raw sensor evidence and rerun both orientation models, follow the [full audit and simulation instructions](RELAY_CONTROL.md#reproduction).

[Physical scoring](../relay_lab/score.py) · [Command replay](../relay_lab/score_replay.py) · [Forecast replay](../relay_lab/score_rollout.py) · [Portable audit](../relay_lab/score_report.py)

## Design and scope

A joint pass requires final target-center error **≤10 mm** and maximum planar displacement **≤20 mm** from reset for each of two neighbors. We check every 240 Hz physics tick, including approach, lift and settling. Each controller can use at most five pushes, including the opening probe. Franka operates in Isaac Sim. The trials measure simulated manipulation with RGB-D tracking and visual feedback.

The [frozen schedule](../relay_lab/robot.py) assigns 27 new layouts to each of four held-out target shapes. The families also vary friction and neighbor geometry. West and East rotate the approach by opposite angles. A family comparison cannot isolate any one of those changes. Both controllers receive the same initial layout and goal with independent observations. V46 runs first in each pair. Earlier releases use different tests, so comparisons here use the V46 runs captured for V92.

The [qualification set](../reference/relay/gate/results.json) used 12 other starts with familiar shapes. Both controllers passed 7/12. V92 exceeded the drift limit once and V46 three times. Their respective P95 planning times were 99.91 ms and 81.21 ms. V92 cleared qualification. Its outcomes remain separate from the main results and the six-way ablation panel.

We resample whole layouts within family 5,000 times with seed 15137. This keeps the two controllers paired and preserves overlap among windows from the same trial. Brackets report 95% intervals. Single-controller success rates use Wilson intervals. McNemar's test compares only the pairs with different outcomes.

The [promotion rule](../relay_lab/criteria.py) requires at least 67 passes on the 108 new layouts, more passes than V46, no additional breaches and planning P95 below 100 ms. It also requires retention of the last learning round and at least 30 four-step forecasts with the upper 95% confidence limit of the pooled mean below 10°. The [selection record](../reference/relay/promotion.json) determines the default simulation controller.
