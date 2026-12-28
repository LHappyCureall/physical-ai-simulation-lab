# V120 · Eight more placements and one more drift breach

[Explore the paired trials](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#trials) · [Films](FINALE_VIDEO.md) · [Controller](FINALE_CONTROL.md) · [Scores](../reference/finale/scores/summary.json) · [Recount the trials](#recount-the-trials)

**V120 passed 72 of 108 layouts (66.67%)** against 64 for V116 (59.26%). Most of the gain came from the rotated East approach. V120 met the planning target with **64.23 ms P95** and needed another ten passes to clear 75%. Its neighbors exceeded the 20 mm limit on 15 layouts, one more than V116. **V46 remains the default** under the [promotion rule](../reference/finale/promotion.json).

## Joint performance on fresh layouts

A joint pass requires a final target error of at most 10 mm and displacement of each neighbor at most 20 mm throughout the trial. V120 placed 75 targets within tolerance, with three disqualified by drift. V116 placed 68 within tolerance and lost four to drift.

Both controllers passed 60 of the same layouts and failed 32. **V120 gained 12 passes and lost four**. The estimated difference was +7.41 percentage points with a family-stratified 95% bootstrap interval of [+0.93, +14.81]. The exact two-sided McNemar test on the 16 discordant pairs gives *p* = 0.0768. The methods disagree at the 5% threshold, so the size and repeatability of this gain remain uncertain.

| Measure | V116 | V120 |
|---|---:|---:|
| Pass rate with 95% Wilson interval | 59.26% [49.83, 68.05] | 66.67% [57.34, 74.85] |
| Any drift breach | 14 | 15 |
| Goal missed within the drift limit | 30 | 21 |
| Mean final target error | 12.37 mm | 12.39 mm |
| Mean absolute longitudinal error | 7.30 mm | 7.46 mm |
| Mean absolute lateral error | 8.33 mm | 7.65 mm |
| Mean peak neighbor drift | 14.30 mm | 14.65 mm |
| Passes completed on push five | 8 | 10 |

![V116 and V120 joint outcomes, final pushes, ablations and measured planning times](../reference/finale/franka.png)

| Family | V116 passes / 27 | V120 passes / 27 | V120 only | V116 only | V116 breaches | V120 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 15 | 16 | 2 | 1 | 3 | 3 |
| High | 19 | 20 | 2 | 1 | 1 | 1 |
| West | 21 | 22 | 2 | 1 | 3 | 3 |
| East | 9 | 14 | 6 | 1 | 7 | 8 |

East accounts for five of the eight net gains and eight of V120’s 15 breaches. On [East 007](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?layout=east-7&push=4#trials), V116 reached the goal on push three but moved a neighbor 22.58 mm. V120 took four pushes and passed with 8.94 mm target error and 16.45 mm peak drift.

## What happened to the fifth push?

V120 searched for a fourth push on **55 layouts**. It physically verified 84 two-contact queues under five material hypotheses and judged 71 feasible. In 42 searches it issued a single-stroke plan. In two it found no admissible action. **Eleven searches issued the first command of a two-contact plan.** Nine of those layouts passed.

- Three passed after the fourth push, so the arm stopped.
- Eight executed a fifth push after a fresh RGB-D observation. Six passed. Every fifth command differed from the earlier proposal by at least 3.97 mm in a start or end coordinate.
- On [West 001](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?layout=west-1&push=4#trials), the fourth command left the target 19.00 mm away. The revised fifth stroke finished at 7.22 mm, with 15.67 mm peak neighbor drift. On [High 007](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?layout=high-7&push=4#trials), replanning reduced error from 24.79 to 16.68 mm and still missed.

![Each paired layout, the two-contact decisions and measured tilt](../reference/finale/terminal.png)

The planner selected these 11 layouts for a two-contact attempt. V116 passed seven of them, and the two arms could already be in different states by push four. Both controllers searched at push four on 47 layouts. V120 passed 24 and V116 passed 19. When we restrict that comparison to the 18 layouts whose first three commands differed by less than 1 mm per coordinate and one simulation tick in duration, only one outcome differs. None started push four with exactly identical command histories. Assigning the whole gain to the joint planner would require a controlled intervention.

### How often did the return estimate change a command?

Removing the [terminal value cost](FINALE_VALUE.md) from the same feasible queues changes **7 of 80** issued fourth or fifth commands. Two switches occur on the fourth push and five on the fifth. The seven recorded V120 trials produced two passes. Removing the tilt cost separately changes two choices, both on trials that also changed somewhere under return-cost removal. Replacing the learned value fee with the regression-only control changes **none** of the 80 issued commands. The comparison keeps the earlier candidate search fixed. The outcomes of the unchosen moves remain unknown.

## Tilt and displacement

Neither controller reached **45° of tilt** on the paired panel. The largest excursions were 1.33° for V116 and 15.99° for V120. The scorer measures the angle of each body’s local up axis from vertical at every physics tick. It reports the first crossing and the final tilt separately. Tipping is diagnostic and leaves the joint pass rule unchanged.

V120’s tilt score reached the 0.15 warning threshold on 18 issued commands. The score measures modeled severity. It has no direct probability interpretation. With no 45° events here, the panel cannot establish whether the guard prevents tipping.

The first displacement breach came during descent, push and lift on 2, 12 and 1 V120 layouts respectively, compared with 1, 10 and 3 for V116. On [East 002](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?layout=east-2&push=3#trials), a neighbor leaned 15.99° on push three. Peak displacement reached 31.10 mm over the trial. Even a transient lean can coincide with excessive drift.

## Planning and perception costs

| Decision group | V116 calls | V116 P95 | V120 calls | V120 P95 |
|---|---:|---:|---:|---:|
| All decisions | 472 | 65.85 ms | 468 | 64.23 ms |
| Probe | 108 | 38.05 ms | 108 | 39.53 ms |
| Issued post-probe command | 288 | 68.96 ms | 279 | 67.76 ms |
| Rejected search | 4 | 54.63 ms | 4 | 49.36 ms |
| Stop before search | 72 | 1.14 ms | 77 | 0.05 ms |

**467 of 468 V120 decisions finished in under 80 ms.** P95 was 60.79 ms for the 55 fourth-push searches and 87.17 ms for the ten decisions that required a retry. V120’s all-call P95 had a 95% interval of [62.17, 67.22] ms. The paired reduction relative to V116 was 1.62 ms [−2.70, 5.08].

Planning includes GPU synchronization and retries. It excludes rendering, image acquisition, visual feedback updates and robot motion. V120 used 351 frames at 15 Hz and 2,434 at 30 Hz in simulation time. The P95 for registration and feedback computation was 17.54 ms.

All 283 post-probe V120 searches used the CUDA screen, retaining 9,968 of 24,155 candidates. The second-push generator supplied 1,728 proposals. Franka executed 42 of them. Removing only the angular ranking cost changes six commands on the recorded feasible queues.

## How much rotation error accumulated?

The [rollout audit](../reference/finale/rollout.json) gives V115 and V119 the same RGB-D history and subsequent executed commands. Both models predict forward without another observation. In the physical trial Franka replans between pushes. Of 116 windows where two queued commands could be compared with two later executions, only nine matched both exactly. The audit therefore measures open-loop model error along recorded trajectories.

| Horizon | Available windows | V119 mean on all available | V115 mean on 27 complete sequences | V119 mean on those 27 |
|---|---:|---:|---:|---:|
| 1 push | 279 | 6.44° | 6.82° | 6.90° |
| 2 pushes | 171 | 9.75° | 10.22° | 10.29° |
| 3 pushes | 80 | 11.35° | 13.45° | 13.16° |
| 4 pushes | 27 | 13.07° | 13.60° | 13.07° |

![Target orientation errors on all windows and on the same 27 complete sequences](../reference/finale/rollout.png)

On the same 27 complete V120 sequences, V119 reduced the four-step mean target SO(3) error by **0.53° [0.16, 0.93]**. The median was 8.62° and P95 reached 45.16°. Fifteen errors were below 10°. The mean’s 95% interval was [8.13°, 19.08°]. Stability requires at least 30 windows and an upper bound under 10°. **Both conditions failed.** Early successful stops and failures affect which layouts contribute to the longer horizons.

Twenty-six complete sequences had pair contact on at least two pushes. Mean error on this subset was 12.04° for V115 and 11.48° for V119. The largest V119 errors came from [East 023](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?layout=east-23&push=2#trials) at 62.93° and [East 010](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html?layout=east-10&push=2#trials) at 54.17°. Both placements passed their physical tests. The [angular audit](FINALE_WORLD.md) examines the uncertainty and signed angular momentum estimates.

The separate V116 trials produced 32 complete sequences. On that shared set of commands the four-step means were 14.00° for V115 and 13.88° for V119. The two controllers generated different trajectories, so the comparisons above pair forecasts within each controller’s runs.

## Independent ablations

Franka ran all five policies on the same 12 [additional starts](../reference/finale/scores/ablate.json), three per family. The two columns before P95 show discordant outcomes relative to full V120.

| Variant | Passes | Drift breaches | Full only | Variant only | P95 |
|---|---:|---:|---:|---:|---:|
| `noreturn` without the new terminal utility and paired search extension | 9 | 2 | 0 | 0 | 68.33 ms |
| `notip` without the tilt penalty and its camera trigger | 9 | 2 | 0 | 0 | 57.44 ms |
| `nospin` with V115 angular forecasts | 9 | 2 | 0 | 0 | 65.09 ms |
| `fixed` with a fixed base shortlist of 40 | 8 | 2 | 1 | 0 | 64.15 ms |
| `full` | 9 | 2 | — | — | 55.59 ms |

The only pass discrepancy occurred on West 001 in this panel. The fixed budget ended 10.56 mm from the goal and full V120 at 8.76 mm. Both stayed within 20 mm drift. The full controller reached the fourth search on just three layouts, issued one two-contact plan and encountered no 45° tilt. This panel gives limited evidence about the effect of the terminal and tilt components.

## Which runs count?

Each [paired reset](../reference/finale/scores/paired.json) ran V116 first and V120 second. Both received the same scheduled initial poses, goal and physical properties. Each arm used its own RGB-D observations and contact measurements. The low and high friction families and the two rotated approaches use familiar shape families in new configurations. These comparisons cannot isolate friction or establish transfer to entirely new shapes.

The [scorer](../finale_lab/score.py) checks both neighbors against their own reset centers at **every 240 Hz physics tick**. It keeps all assigned trials, including rejections. We resample layouts within each family 5,000 times using seed 15137, keeping the paired runs and overlapping forecast windows together. Intervals are 95% bootstrap intervals unless labeled Wilson. Family and action-subset comparisons are exploratory.

The [qualification panel](../reference/finale/gate/results.json) uses 12 separate starts. V116 passed ten with one drift breach and a planning P95 of 78.67 ms. V120 passed six with two breaches and a P95 of 62.53 ms. **V120 failed both the placement and drift qualification checks.** The held-out test and ablations continued with the [frozen models](../reference/finale/freeze.json). The [promotion rule](../finale_lab/criteria.py) also requires at least 82 main-panel passes, more passes than V116, no extra drift breaches, P95 below 80 ms, retained learning updates and a four-step rotation upper confidence bound below 10° across at least 30 windows.

The [source manifest](../reference/finale/scores/sources.json) covers 216 paired executions and 60 ablations. The [sensor replay](../reference/finale/scores/replay.json) checks 1,185 planner decisions, 976 executed pushes, 614,225 physics ticks and 7,002 visual feedback updates. Qualification, model fitting and video rendering are separate.

## Recount the trials

The [offline review](../examples/v120-review.zip) works with Python 3.10 or newer. Choose a new filename for the CSV.

```sh
python -S examples/v120-review.zip
python -S examples/v120-review.zip --csv v120-pairs.csv
```

Extract `inspect.html` to step through both arms side by side. Use **Issued a push from a two-contact finish** to inspect the fourth command and the outcome of the fifth decision. The frame details show peak tilt, drift, angular forecasts and the estimated terminal return.

The CSV records individual planning calls, including time spent on retries and stop decisions. An empty `full_queue_followed` means there was no fifth push to compare with the queued command.

```python
import csv
from statistics import quantiles

with open("v120-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108

for arm in ("v116", "full"):
    passes = sum(float(r[arm+"_final_mm"]) <= 10 and
                 float(r[arm+"_peak_mm"]) <= 20 for r in rows)
    calls = [float(r[key]) for r in rows for key in r
             if key.startswith(arm+"_call") and key.endswith("_ms") and r[key]]
    p95 = quantiles(calls, n=20, method="inclusive")[-1]
    tips = sum(bool(r[arm+"_first_tip_push"]) for r in rows)
    print(arm, passes, "passes,", tips, "layouts with a tip, P95", round(p95, 2), "ms")

queued = [r for r in rows if r["full_push4_queue"] == "2"]
continued = [r for r in queued if r["full_queue_followed"]]
print(len(queued), "pairs started,", len(continued), "fifth commands,",
      sum(r["full_queue_followed"] == "True" for r in continued), "exact matches")
```

The ZIP checks reported aggregates with the Python standard library. [Full reproduction](FINALE_CONTROL.md#reproduction) also runs camera registration, candidate screening, contact verification, forecast reconstruction and interval estimation.
