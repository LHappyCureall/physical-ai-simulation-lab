# V116 · Two more placements, four fewer drift breaches

[Explore the paired trials](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#trials) · [Films](RESERVE_VIDEO.md) · [Controller](RESERVE_CONTROL.md) · [Scores](../reference/reserve/scores/summary.json) · [Recount the trials](#recount-the-trials)

**V116 passed 74 of 108 layouts (68.52%)** against 72 for V112 (66.67%). Both controllers put the target within 10 mm on 76 layouts. The difference came from preserving the neighbors’ positions on more of those placements. Drift disqualified four accurate placements for V112 and two for V116.

V116 met the planning budget with **71.94 ms P95**. It needed eight more passes to clear the 75% target and produced only 23 complete four-step rotation forecasts, below the required 30. **V46 remains the default.** V112 is the experimental comparator on this panel. [Review the decision](../reference/reserve/promotion.json).

## Joint performance on fresh layouts

A joint pass requires a final target error of at most 10 mm and displacement of each neighbor at most 20 mm throughout the trial. The two controllers passed 66 of the same layouts and both failed 28. V116 gained eight passes and lost six. The estimated difference was **+1.85 percentage points** with a paired 95% interval of [−4.63, +8.33]. The two-sided exact McNemar test gives *p* = 0.7905. The panel leaves substantial uncertainty about the direction of the effect.

| Measure | V112 | V116 |
|---|---:|---:|
| Pass rate with 95% Wilson interval | 66.67% [57.34, 74.85] | 68.52% [59.25, 76.51] |
| Any drift breach | 14 | 10 |
| Goal missed within the drift limit | 22 | 24 |
| Mean final target error | 10.56 mm | 11.76 mm |
| Mean absolute longitudinal error | 6.46 mm | 7.28 mm |
| Mean absolute lateral error | 7.06 mm | 7.59 mm |
| Mean peak neighbor drift | 14.48 mm | 13.94 mm |
| Passes completed on push five | 5 | 3 |

![V112 and V116 joint outcomes, final pushes, ablations and measured planning times](../reference/reserve/franka.png)

| Family | V112 passes / 27 | V116 passes / 27 | V116 only | V112 only | V112 breaches | V116 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 23 | 23 | 2 | 2 | 3 | 4 |
| High | 22 | 22 | 1 | 1 | 3 | 2 |
| West | 8 | 11 | 3 | 0 | 3 | 0 |
| East | 19 | 18 | 2 | 3 | 5 | 4 |

West showed the largest gain and the clearest remaining problem. V116 kept both neighbors within bounds on all 27 starts, yet missed the goal on 16. On [West 001](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=west-1&push=3#trials), the first neighbor tipped and RGB-D registration lost it after push three. Franka stopped 34.06 mm from the goal. The scorer counts that run as a failure and retains both available post-probe forecasts. The [additional tilt check](RESERVE_CONTROL.md#additional-diagnostic-after-observing-a-tip) is separate from the original drift limit.

## Did earlier contacts help?

On pushes three and four, the [remaining-budget model](RESERVE_REACH.md) predicts the chance of a joint pass, expected shortfall beyond tolerance, progress and urgency. The planner adds possible contacts when urgency reaches 40% or expected shortfall reaches 6 mm. The [audit](../reserve_lab/score.py) reconstructs these forecasts from RGB-D and the inferred friction, then checks the exact retained command after refinement.

| What reached the planner or arm | V116 |
|---|---:|
| Triggered searches | 51 on 35 layouts |
| Additional commands proposed | 3,503 |
| Retained by the GPU screen | 791 |
| Reviewed queues starting with an added contact | 56 |
| Queues that passed verification | 44 |
| Added contacts physically executed | 11 on 11 layouts |
| Joint passes on these layouts | 4 |

Several reviewed queues can start with the same command. Of the 11 contacts that Franka executed, six occurred on push three and five on push four. V112 passed five of those 11 layouts. The trigger selects particularly difficult states, and the controllers can diverge before reaching them. This group describes what happened after selection. The separate `noearly` ablation tests the intervention.

- On [East 026](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=east-26&push=4#trials), both controllers had about 22 mm of target error after three pushes. Franka’s proactive fourth push under V116 brought it to 7.28 mm. V112 finished at 10.89 mm after five pushes.
- On [High 002](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=high-2&push=4#trials), V116 had already spent 19.55 mm of its 20 mm drift allowance by the third push. Its proactive fourth push cut the target error by only 2.96 mm. The final error was 24.62 mm. V112 finished at 7.79 mm.

![First proactive push by layout and first drift breach by movement phase](../reference/reserve/recovery.png)

The existing short-contact retry remained available after every primary candidate failed verification. V116 tried it 15 times across ten layouts and issued 12 short pushes on nine layouts. **None of those nine layouts passed.** A useful next test is whether an earlier move can preserve enough sideways clearance for a final correction. The trial to measure is a replay from the same pre-contact state, including the option to decline a short push.

## When did neighbors cross the limit?

Six layouts breached under both controllers, eight only under V112 and four only under V116. V112 first crossed the limit 12 times during a push and twice during lift. V116 first crossed it ten times during a push and never during lift. Both prior lift failures, West 014 and East 024, still missed the target under V116.

[East 024](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=east-24&push=3#trials) shows why the lift matters. On the third action V112 recorded peak displacement of 14.71 mm through the end of the push, then 20.07 mm during lift. V116 stayed within 18.67 mm over the entire run but finished 11.80 mm from the goal.

For each post-probe action, the scorer compares peak drift through the push, including approach and descent, with peak drift during lift. It sets negative increases to zero. The 95th percentile of this extra motion fell from 2.52 mm over 271 actions to 1.92 mm over 275. The [release audit](../reference/reserve/release.json) separates observed growth from requested corrections.

V116 sampled 2,612 RGB-D frames during control, including 1,126 during lift. The camera registered both neighbors in just 233 of those 1,126 frames (20.7%). When a neighbor was missing, the controller retained the largest previously observed drift for that neighbor. The desired offset changed on 32 lift frames across 28 layouts before smoothing. V112 took 866 frames, all during pushes. Both controllers passed 13 of the 28 layouts where V116 changed a lift setpoint. Different contact choices and observations limit what this comparison can establish about the feedback itself.

## Planning and perception costs

| Decision group | V112 calls | V112 P95 | V116 calls | V116 P95 |
|---|---:|---:|---:|---:|
| All decisions | 466 | 73.92 ms | 467 | 71.94 ms |
| Probe | 108 | 38.30 ms | 108 | 38.85 ms |
| Issued post-probe command | 271 | 79.02 ms | 275 | 76.55 ms |
| Rejected search | 2 | 44.21 ms | 3 | 40.29 ms |
| Stop before search | 85 | 0.05 ms | 81 | 0.04 ms |

Ten of 467 V116 decisions reached or exceeded 80 ms. The P95 for the 15 retries alone was 82.87 ms. The 95% interval for V116’s all-call P95 was [70.21, 74.93] ms. The paired reduction relative to V112 was 1.98 ms [−1.98, 6.63].

Planning time includes GPU synchronization. It excludes rendering, image acquisition, visual servo updates and robot motion. The V116 servo spent 18.75 ms P95 on registration and feedback computation. One of 2,096 fast frames exceeded the 33.33 ms period. The 15 Hz and 30 Hz rates refer to simulation time.

All 278 V116 post-probe searches ran the CUDA screen, retaining 9,873 of 22,373 candidates. The second-push generator supplied 1,728 proposals, of which Franka executed 38. Removing the angular ranking term while holding the reviewed queues fixed changed six first commands, all on pushes three through five. This comparison holds the candidate set fixed. It cannot measure the effect of executing a different command.

## How much rotation error accumulated?

The [rollout audit](../reference/reserve/rollout.json) gives V111 and V115 the same RGB-D history and subsequent commands recorded during a V116 trial. Each prediction runs without another observation. The robot can replan between pushes in the physical trial. Of 103 windows where two forecasted commands could be compared with two later executions, nine matched both commands. These scores evaluate model error on executed actions. They do not measure the accuracy of an unchanged four-action plan.

| Horizon | Available windows | V115 mean on all available | V111 mean on the same 23 complete sequences | V115 mean on those 23 |
|---|---:|---:|---:|---:|
| 1 push | 275 | 5.93° | 8.37° | 8.35° |
| 2 pushes | 167 | 9.41° | 13.66° | 12.20° |
| 3 pushes | 72 | 13.51° | 16.32° | 16.02° |
| 4 pushes | 23 | 14.68° | 15.34° | 14.68° |

![Mean target rotation errors on all observed windows and on the 23 complete sequences](../reference/reserve/rollout.png)

On the 21 complete sequences from the separate V112 executions, the V111 and V115 means were 19.49° and 18.53°, respectively. These runs followed different trajectories. We compare the two models within each set of commands.

On V116 commands, the four-step mean SO(3) error fell by 0.67° [−0.70, 2.41]. V115 recorded a median of 11.08° and a P95 of 42.08°. Only 11 of 23 errors fell below 10°. The mean’s 95% interval was [8.88°, 21.82°]. Fifteen of the complete sequences came from West. Early successful stops and failures affect which layouts contribute to this metric.

Twenty-one complete sequences had pair contact on at least two pushes. Mean error on this subset was 15.14° for V111 and 14.92° for V115. The two largest V115 errors came from [East 005](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=east-5&push=2#trials) at 77.15° and [West 016](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=west-16&push=2#trials) at 43.71°. See the [angular audit](RESERVE_WORLD.md) for uncertainty estimates and signed momentum predictions.

## Independent ablations

Franka ran all five policies on the same 12 [additional starts](../reference/reserve/scores/ablate.json), three per family. “Full only” and “Variant only” count layouts where just one of the two controllers passed.

| Variant | Passes | Drift breaches | Full only | Variant only | P95 |
|---|---:|---:|---:|---:|---:|
| `noearly` without the remaining-budget model or extra contacts | 6 | 1 | 2 | 0 | 66.59 ms |
| `nolift` with the earlier drift bound and camera policy | 6 | 0 | 2 | 0 | 61.56 ms |
| `norisk` without angular scoring or warnings | 7 | 1 | 1 | 0 | 55.13 ms |
| `fixed` with a fixed ordinary shortlist of 40 | 9 | 0 | 0 | 1 | 68.20 ms |
| `full` | 8 | 0 | — | — | 59.96 ms |

The extra pass for `fixed` came from Low 000, where it finished at 9.7 mm and full V116 at 16.3 mm. The full policy gained its two passes over `noearly` on Low 001 and East 002. On East 002 the variant missed by only 0.013 mm beyond tolerance. All five controllers failed the three West starts. One layout changes the measured rate by 8.33 percentage points, so these comparisons need a larger panel before choosing a budget.

## What was held fixed?

V112 and V116 each ran on every [paired reset](../reference/reserve/scores/paired.json). V112 went first. Both controllers had the same assigned centers, goal, properties and five-push budget, including the probe. Each run received its own camera observations and contact measurements. The four scene families combine familiar shapes with different approach angles and friction. This design tests transfer across scene configurations. It cannot isolate friction or establish performance on unseen shapes.

The [scorer](../reserve_lab/score.py) checks both neighbors against their respective reset centers at **every 240 Hz physics tick**. It keeps all assigned trials, including rejections, and resamples complete layouts within each family 5,000 times with seed 15137. The paired runs and overlapping forecast windows stay together. Intervals are 95% bootstrap intervals unless labeled Wilson. Comparisons within families or selected groups of decisions are exploratory.

On the 12 separate [qualification starts](../reference/reserve/gate/results.json), both controllers passed eight layouts and breached on two. Planning P95 was 89.52 ms for V112 and 69.96 ms for V116. The [automatic promotion rule](../reserve_lab/criteria.py) also requires at least 82 passes on the main panel, more passes than V112, no extra breaches, P95 below 80 ms, retained learning updates and a four-step rotation upper confidence bound below 10° across at least 30 windows.

The [source manifest](../reference/reserve/scores/sources.json) covers 216 main executions and 60 ablations. The [sensor replay](../reference/reserve/scores/replay.json) checks the 1,215 decisions, 1,012 executed pushes, 636,773 physics ticks and 5,091 visual servo updates. Qualification, model fitting and video rendering are separate.

## Recount the trials

The [offline review](../examples/v116-review.zip) works with Python 3.10 or newer. Choose a new filename for the CSV.

```sh
python -S examples/v116-review.zip
python -S examples/v116-review.zip --csv v116-pairs.csv
```

Extract `inspect.html` to step through the paired trajectories locally. Use **Issued a proactive contact** to find layouts where a new contact reached the arm. **Feedback changed the setpoint during lift** locates updates before servo smoothing.

The CSV lists each decision time. The pooled P95 includes the cost of retries and decisions to stop.

```python
import csv
from statistics import quantiles

with open("v116-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108

for arm in ("v112", "full"):
    passes = sum(float(r[arm+"_final_mm"]) <= 10 and
                 float(r[arm+"_peak_mm"]) <= 20 for r in rows)
    calls = [float(r[key]) for r in rows for key in r
             if key.startswith(arm+"_call") and key.endswith("_ms") and r[key]]
    p95 = quantiles(calls, n=20, method="inclusive")[-1]
    lifts = sum(r[arm+"_first_breach_phase"] == "lift" for r in rows)
    print(arm, passes, "passes,", lifts, "lift breaches, P95", round(p95, 2), "ms")

issued = [sum(r[f"full_push{k}_early_selected"] == "True" for k in (3, 4))
          for r in rows]
print(sum(issued), "early contacts on", sum(n > 0 for n in issued), "layouts")
```

The ZIP checks the published scores with the Python standard library. [Full reproduction](RESERVE_CONTROL.md#reproduction) adds RGB-D registration, candidate screening, contact verification, forecast reconstruction and interval estimation.
