# V136 · Can a different third push improve the finish?

[108 paired layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#trials) · [Films](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html#film) · [Reproduce in Isaac Sim](PIVOT_CONTROL.md) · [Offline review](#recount-the-trials)

**V136 planned faster and finished one fewer layout successfully.** On 108 new starts V132 passed 75 (69.44%) and V136 passed 74 (68.52%). Both reached the target 76 times. Neighbor motion invalidated one of those finishes for V132 and two for V136. The new policy needed eight more passes to exceed 75%.

Planning P95 fell from **64.26 to 61.23 ms**. On the same four-command sequences, mean rotation error fell from 17.23° to **16.13°**, still above the 10° target. The [promotion rules](../pivot_lab/criteria.py) keep **V46** as the default.

## What is fixed?

The experiment asks two different questions at two different checkpoints.

* **Development.** In [V133](PIVOT_BRANCHES.md), Franka revisited 24 historical states immediately before push three. Moving a nominal endpoint 4 mm left or right from the same checkpoint made the resulting contacts directly comparable. Those outcomes informed the [V134 actor](PIVOT_POLICY.md) and [lateral controller](PIVOT_LATERAL.md).
* **Independent evaluation.** Both controllers start from the same measured **first** push on each of 108 new layouts. Each now chooses its own second push, so it can reach a different state before push three. A pair measures the combined effect of the entire controller. The two policies on that pair need not see the same third-push observation.

The [frozen inputs](../reference/pivot/freeze.json) include the branch records, model receipts and online code. In the [12-start qualification](../reference/pivot/gate/results.json), both controllers passed eight layouts. V136 registered zero neighbor breaches and a planning P95 of 56.29 ms. V132 registered one breach and a P95 of 67.45 ms. The main comparison and component controls use another 108 and 12 starts respectively. None of these test outcomes retrain the policy. Low, High, West and East vary shape, friction and layout together. The [schedule](../pivot_lab/robot.py) rotates the West and East lanes in opposite directions and checks for reused layouts.

## What counts as a success?

Franka has up to five pushes including the probe. The yellow target must finish within **10 mm** of the goal. Both neighbors must stay within **20 mm** of their initial centers over the entire trial. The [physical scorer](../pivot_lab/score.py) checks horizontal distances at 240 Hz during approach, descent, pushing, withdrawal, lift and settling. A later recovery cannot erase a breach.

The two arms independently plan the first command from one initial RGB-D observation. The command must match the single recorded probe. Each continuation restores the measured object transforms, velocities, arm joints and drive targets in a fresh simulation configuration. Both arms use the same three post-probe exposures. The [scorer](../focus_lab/score_trace.py) verifies the shared prefix digest. The [replay](../pivot_lab/score_replay.py) reselects later actions, camera requests and servo setpoints. Resetting the physics engine can change transient solver caches. V132 runs first in each pair.

## Where did the outcomes change?

| Family | V132 passes / 27 | V136 passes / 27 | Gained | Lost | V132 breaches | V136 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 17 | 17 | 2 | 2 | 4 | 3 |
| High | 20 | 17 | 0 | 3 | 1 | 3 |
| West | 24 | 24 | 1 | 1 | 0 | 0 |
| East | 14 | 16 | 2 | 0 | 6 | 6 |

Both passed 69 layouts and failed 28. V136 gained five and lost six. The estimated change was **−0.93 percentage points** with a 95% interval of [−6.48, +4.63] points. We resampled 27 whole pairs per family 5,000 times using seed 15137. The exact two-sided McNemar test on the 11 disagreements gives *p* = 1.00. These trials leave room for gains or losses on new layouts.

![All 108 paired outcomes, component controls and planning times](../reference/pivot/franka.png)

Two [films](PIVOT_VIDEO.md) show why a better second push can be hard to judge. In [West 000](../reference/pivot/action-pair.mp4), V136 cut the target error to 29.98 mm after push two, compared with 63.96 mm for V132. It finished at **2.97 mm** while V132 missed by 20.45 mm. In [High 023](../reference/pivot/regression-pair.mp4), V136 also made faster initial progress. It reached 44.39 mm after push two while V132 left the target 103.86 mm away. On push four V136 brought the target within 8.86 mm but drove a neighbor **23.43 mm** from reset. V132 used all five pushes and passed.

## Did the new contacts or steering close the gap?

The first change larger than 1 mm at either end of a nominal path occurred on push three in 54 pairs, including two gains and three losses. Only eight pairs first crossed this threshold on push two. This comparison ignores push duration, feedback and unmatched additional pushes.

Of 108 third decisions, 93 involved a search. The [V134 actor](PIVOT_EFFECTS.md) added **268 alternatives** in 90 searches. Of these, 33 reached the final material checks, 32 passed both the drift and approach filters, and Franka executed nine. Five of those layouts passed. V132 had the same pass or fail result on all nine. These outcomes cannot tell us what would have happened had we forced a different proposal.

![Final target locations, third-push proposal counts and steering interventions](../reference/pivot/overview.png)

The new lateral correction changed **27 of 2,838** servo requests across 22 pushes and 19 layouts. The median change was 1.25 mm. We compared each request with V132 at the same observed pose and preceding request. The oblique camera recovered 315 missing body poses during approach and 2,665 during servo feedback. Among servo frames, 1,684 had three valid poses after combining views and 213 still had none.

| Terminal measure | V132 | V136 |
|---|---:|---:|
| Mean target error | 10.48 mm | 10.50 mm |
| Mean absolute lateral error | 7.34 mm | 7.90 mm |
| Mean absolute longitudinal error | 5.84 mm | 5.60 mm |
| Mean peak neighbor drift | 13.94 mm | 14.20 mm |

After counting drift breaches first, **17 of 22** V136 goal misses had a larger lateral than longitudinal error. Four fell short and one overshot. Of the 12 first drift crossings, five happened on push two, five on push three and two on push four. Eleven occurred during horizontal motion and one during lift.

## What did a shorter search save?

V136 can stop expansion when it finds a feasible two-push route with predicted neighbor drift at most 18 mm. At decision two the final search reached depth three on 24 layouts, down from 70 under V132. The mean number of candidates evaluated fell from 89.47 to 82.51.

| Decision | V132 calls | V136 calls | V132 P95 | V136 P95 |
|---|---:|---:|---:|---:|
| Probe | 108 | 108 | 37.98 ms | 37.98 ms |
| Second | 108 | 108 | 68.79 ms | 62.33 ms |
| Third | 108 | 108 | 68.31 ms | 66.66 ms |
| Fourth | 93 | 93 | 58.01 ms | 58.29 ms |
| Fifth | 55 | 56 | 52.28 ms | 54.27 ms |
| All calls | 472 | 473 | 64.26 ms | 61.23 ms |

The P95 reduction across all calls was **3.04 ms** [1.22, 6.28] in the paired bootstrap. Three V132 calls and one V136 call took at least 80 ms. Timing includes stops and approach decisions. It excludes rendering, pose registration, servo execution and travel. The V136 servo image processing P95 alone was 39.75 ms. A 30 Hz simulated update schedule therefore does not demonstrate a 30 Hz wall-clock loop. Fixed execution order and machine load can affect timing.

## What did the 12 extra layouts reveal?

| Controller | Passes / 12 | Breaches | Second P95 | All-call P95 |
|---|---:|---:|---:|---:|
| No additional actor commands | 6 | 3 | 67.74 ms | 67.17 ms |
| V132 steering | 7 | 2 | 61.16 ms | 60.41 ms |
| V131 angular model | 6 | 2 | 63.20 ms | 61.78 ms |
| V132 search depth rules | 8 | 2 | 64.79 ms | 63.04 ms |
| **Full V136** | **6** | **2** | **58.54 ms** | **54.47 ms** |

Restoring the earlier expansion rule preserved all six V136 successes and added East 001 and East 002. In East 002 the [full controller](../reference/pivot/ablate/east/full-002.json) reached 35.51 mm after push two, then stopped for descent safety. The [deeper search](../reference/pivot/ablate/east/nobudget-002.json) moved a neighbor first, left a path to the target and finished at **2.08 mm**. This small fixed-order panel suggests a follow-up. Restore the same post-probe state and compare both expansion rules in randomized order when a two-push plan leaves little clearance for the next descent.

## Did later visual measurements help rotation prediction?

Thirty V136 layouts executed four commands after the probe. On those same commands, the [V135 model](PIVOT_SPIN.md) reduced mean endpoint rotation error by **1.11°** [0.31°, 1.93°] relative to V131. The median was 9.55°, the P95 was 66.86°, and only 15 of 30 errors were below 10°. The 95% interval for the mean was [9.54°, 23.77°]. Its upper end exceeds the promotion limit.

The [matched forecast analysis](PIVOT_WORLD.md) also recomputed that same endpoint after later RGB-D observations. With three, two or one pushes left to predict, the mean errors were 16.21°, 5.69° and 1.97°. The shorter forecasts use extra measurements. The four-step open-loop result remains **16.13°**.

On the [same 287 recorded searches](../reference/pivot/uncertainty.json), changing only the angular model changed warning counts from 89 to 116 but left all proposed contacts unchanged. Replaying a fixed candidate set isolates that decision. The physical control with V131 can reach different observations on later pushes.

## Recount the trials

Download the [portable review](../examples/v136-review.zip) and run Python 3.10 or later. Choose a new CSV filename.

```bash
python -I -S v136-review.zip --csv v136-pairs.csv
```

The archive rechecks scored outcomes, the exact paired test, action selection, camera coverage, observed steering changes and matched prediction windows without external libraries. It uses the published score tables. To recompute the measurements from RGB-D and the original physics recordings, follow [the full instructions](PIVOT_CONTROL.md).

```python
import csv
from collections import Counter

with open("v136-pairs.csv", encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == len({r["full_probe_sha256"] for r in rows}) == 108
assert all(r["v132_probe_sha256"] == r["full_probe_sha256"] for r in rows)
for arm in ("v132", "full"):
    passes = sum(float(r[arm+"_final_mm"]) <= 10 and float(r[arm+"_peak_mm"]) <= 20
                 for r in rows)
    outcomes = Counter(r[arm+"_failure"] for r in rows)
    assert outcomes["pass"] == passes
    print(arm, passes, outcomes)

for stage in ("commands", "verified", "feasible", "safe", "proposed", "issued"):
    print(stage, sum(int(r["full_actor_"+stage]) for r in rows))
```

The 216 paired and 60 component trials contain 972 scored pushes and 614,107 physics ticks. Removing the 156 duplicate probe histories gives **816 executed pushes and 514,649 ticks**. The largest measured absolute difference after restoring an object state component was 1.79 × 10⁻⁷ in native units. The 12 qualification layouts are separate.

The [sensor replay](../reference/pivot/scores/replay.json) reproduced all 1,173 planning decisions, including stops. It also checked 701 approach updates, 6,802 servo updates and 4,317 oblique views. Rebuild both figures with `python -B -m pivot_lab.score_figure reference/pivot` after the score checks.

[Paired scores](../reference/pivot/scores/paired.json) · [Physical ablations](../reference/pivot/scores/ablate.json) · [Summary](../reference/pivot/scores/summary.json) · [Capture digests](../reference/pivot/scores/sources.json) · [Replay](../reference/pivot/scores/replay.json) · [Promotion](../reference/pivot/promotion.json)
