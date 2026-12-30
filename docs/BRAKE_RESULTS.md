# V144 · Can Franka slow a push before a neighbor crosses the limit?

[Study](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html) · [Controller](BRAKE_CONTROL.md) · [Films](BRAKE_VIDEO.md) · [Offline review](#recount-the-trials)

**V144 and V140 each passed 71 of 108 new layouts (65.74%).** Three layouts improved and three regressed. Neighbor breaches fell from nine to eight. The observed difference is too small to establish that braking prevents violations. V144 would need 11 additional passes to exceed 75%.

Pooled planning P95 rose from 83.75 to **86.81 ms** against the 80 ms budget. Mean four-step rotation error was **14.93°** on 31 complete simulated sequences. V144 missed all three performance goals. **V46 remains the default.**

## What is a fair comparison?

Franka has five actions, including the probe. A joint pass requires the target to finish within **10 mm** of its goal and each neighbor to stay within **20 mm** of its own reset center at every physics tick. The [scorer](../brake_lab/score.py) uses unrounded XY distances at 240 Hz. The drift check includes descents, withdrawals, horizontal motion, lift, parking and settling.

The [schedule](../brake_lab/robot.py) assigns 27 new starts each to Low, High, West and East. Both controllers propose the same probe from one RGB-D observation. Franka executes it once. The simulator restores the recorded object state, joints, velocities, drive targets and camera history before each continuation. Later actions and observations evolve independently. The comparison measures whole controllers. Contact caches may differ after restoration, and V140 always runs first.

Qualification uses 12 separate starts. The physical component tests use another 12. The [freeze](../reference/brake/freeze.json) records the controller and weights before any of these panels. Observations influence later actions within each episode. No test outcome updates the learned weights.

On the [qualification panel](../reference/brake/gate/results.json), V140 passed nine layouts and V144 passed eight. Each had one neighbor breach. Planning P95 was 119.68 ms for V140 and 77.75 ms for V144. The [promotion rule](../brake_lab/criteria.py) requires at least as many qualification passes as V140. This check alone keeps V46 as the default. The scheduled paired and component tests still ran to completion.

## Where did the controllers differ?

| Family | V140 passes / 27 | V144 passes / 27 | Gained | Lost | V140 breaches | V144 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 23 | 23 | 1 | 1 | 1 | 2 |
| High | 13 | 14 | 1 | 0 | 5 | 4 |
| West | 17 | 16 | 1 | 2 | 1 | 1 |
| East | 18 | 18 | 0 | 0 | 2 | 1 |

Both passed 68 starts and both failed 34. The 95% interval for the paired gain is **[−4.63, +4.63] percentage points**. For the reduction in breaches it is **[−1.85, +3.70] points**. Each of 5,000 bootstrap draws sampled 27 pairs with replacement inside each family, using seed 15137. The two-sided exact McNemar test on joint outcomes gives *p* = 1.00.

![Paired outcomes for every layout, twelve-start controls and planning times](../reference/brake/franka.png)

V140 reached 72 goals and lost one pass to the neighbor rule. V144 reached 71 goals and kept both neighbors within bounds in all 71. Of its 29 failures that stayed within the drift limit, 22 had a dominant lateral error, six fell short and one went too far. The remaining eight missed the goal and crossed the limit.

The first difference of more than 1 mm between nominal start or end points appeared on push three in 57 pairs, on four in eight and on five in four. The remaining 39 had no such difference over the common pushes. These counts ignore duration, different stopping times and changes from the servo. **None of the three gains had an alarm. All three losses had a shorter request.** The controllers also use different rotation and return models, so these associations cannot isolate the effect of braking.

* **[High 016](../reference/brake/action-pair.mp4)** demonstrates why the final push matters. V144 remained 34.33 mm from the goal after four pushes and finished 4.88 mm away. V140 went from 11.49 to 12.08 mm.
* **[West 016](../reference/brake/regression-pair.mp4)** ended with both neighbors inside the limit. V144 shortened its request on push two. It still needed 26.39 mm after push four and finished 16.36 mm away. V140 reached 8.13 mm.
* **[Low 013](../reference/brake/paired/low/full-013.json)** shows a brake that did not prevent a crossing. On push three the planned contact forecast a 16.69 mm peak and a 4.77% breach probability. The servo shortened its request 14 ticks before the crossing. Drift reached 20.70 mm and V144 finished 28.11 mm from the goal. V140 finished 6.77 mm away with 15.50 mm peak drift.

## How to read a brake event

* **Alarm.** The [observer](BRAKE_STOP.md) infers outward motion separately for each neighbor from the available RGB-D observations. An alarm can occur during the latter part of the push. Each accepted alarm keeps the strongest requested slowdown in effect through lift.
* **Applied trim.** The [servo audit](../brake_lab/score_trace.py) computes the V140 request at the same pose and with the same preceding offset. A positive trim shortens requested travel along the push direction. Lateral steering stays unchanged. The simulator smooths requests before commanding Franka, so a 3 mm trim does not imply a 3 mm change in object position.
* **Recovery.** At the next planning call, the preceding stroke's latched alarm can increase the cost of a high-drift action. The [recount](../brake_lab/score_checks.py) checks the trigger, fee and proposal against the same feasible commands with that fee removed. The robot can select the same contact or stop.

The timing comparison uses the first request change above 10⁻⁶ mm on a layout and the first physical crossing, even if one occurs on a later stroke. A change on the crossing tick is already too late to avoid that violation. A pass following a trim alone cannot establish whether braking prevented a failure.

V144 recorded 78 alarms in 2,858 feedback samples. The alarm latched on 33 strokes. On 30 of those strokes the request changed measurably, covering 28 layouts. Seven of these layouts passed. All eight breaches occurred on a push, four on the second, three on the third and one on the fifth.

On every breached layout the first changed request preceded the crossing. **Seven of the eight crossing strokes** had their own earlier trim, with just 3–17 physics ticks of lead time (12.5–70.8 ms). On [High 022](../reference/brake/paired/high/full-022.json), the trim occurred on push four and the breach on push five.

![High 017 neighbor trajectory, forecast samples, trim timing and available recovery choices](../reference/brake/overview.png)

On [High 017](../reference/brake/paired/high/full-017.json), the planned peak was 11.75 mm. At tick 72 of push two the live forecast reached 23.79 mm, and Franka received an 8 mm shorter request. The neighbor crossed at tick 85, about 54 ms later. Its peak displacement was **30.16 mm**. Earlier warnings, contact speed and the delay between a new request and actual deceleration are worth testing together.

## Did recovery actually change a command?

Thirty-one V144 planning calls followed a latched brake. The count covers every call, including a decision to stop. We count distinct first commands by their two XY endpoints and duration, after feasibility checks and all vetoes but before the visual approach check. Routes that begin with the same command count once.

| Available first commands | Calls | What happened |
|---|---:|---|
| None | 13 | Seven stopped on observed drift, four were already at the goal and two found no verified trajectory |
| One | 3 | The planner could execute the only choice |
| Two or more | 15 | The recovery fee changed the proposed contact twice |

Both changes came from **[East 020](../reference/brake/paired/east/full-020.json)**. On push three the proposal moved from index 0 to 1, shifting the start by **7.67 mm** and the end by **7.81 mm**. On push five it moved from index 3 to 1, shifting the start by **56.83 mm** and the end by **34.40 mm**. Both commands cleared the approach check and went to Franka. The [recorded trial](../reference/brake/peak-pair.mp4) ended 15.09 mm from the goal with 17.39 mm peak drift. Both controllers missed the goal. Removing the fee from the same lists establishes a ranking effect. Measuring a change in success on that layout would require executing alternative continuations from the same two checkpoints.

## What do the physical controls establish?

The [control panel](../reference/brake/ablate) reruns five policies on the same 12 additional layouts. Each row includes three starts per family.

| Variant | Passes / 12 | Breaches | Layouts with a shorter request | Planning P95 |
|---|---:|---:|---:|---:|
| Monitor without braking (`nobrake`) | 9 | 1 | 0 | 100.59 ms |
| Restore V138 return pricing (`norl`) | 7 | 1 | 2 | 88.46 ms |
| Restore V139 angular prediction (`nospin`) | 7 | 2 | 4 | 95.73 ms |
| Omit recovery fee (`norecover`) | 8 | 1 | 2 | 90.70 ms |
| Full V144 | 7 | 1 | 3 | 87.75 ms |

The full controller received three recovery calls here. **None changed a proposal.** The apparent gains from switching off braking or recovery also occurred without activation. On all three disagreeing layouts below, neither compared arm logged an alarm, a latch, a shorter request or an active recovery call.

| Control that passed | Target error, control / full | Largest center difference at end of push two | First different nominal command |
|---|---:|---:|---:|
| [High 001](../reference/brake/ablate/high/norecover-001.npz) · `norecover` | 6.13 / 10.98 mm | 0.14 mm | Push 4 |
| [High 002](../reference/brake/ablate/high/nobrake-002.npz) · `nobrake` | 6.89 / 11.14 mm | 0.24 mm | Push 3 |
| [East 002](../reference/brake/ablate/east/nobrake-002.npz) · `nobrake` | 9.91 / 23.10 mm | 5.91 mm | Push 3 |

In these three pairs the recorded object centers matched throughout the probe and Franka received the same nominal second command. The trajectories diverged during that push, before later commands diverged. To check the third column, compare `state[end, :, :2]` in the two NPZ files at `end = strokes[1].end` from the [control scores](../reference/brake/scores/ablate.json). Take the largest of the three Euclidean XY distances and convert meters to millimeters. These differences make the small control panel unsuitable for assigning a success-rate effect to the brake. Future comparisons should repeat identical policies after reset and branch from states where a brake actually fires.

## Planning, return and rotation

**Planning.** Of 472 V144 planning calls, 35 took at least 80 ms. The second and third decisions accounted for 25 of those 35. Second-decision P95 fell from 98.04 to 93.96 ms while third-decision P95 increased from 84.79 to 89.96 ms. Pooled timing includes stop calls and excludes rendering, image registration, servo updates and motion. The paired 95% interval for the pooled P95 increase is [−3.11, +9.45] ms. Host load and fixed run order limit timing comparisons.

**Model influence.** V144 reviewed 1,083 feasible candidates in 289 planning calls. On those recorded candidate sets, removing the direct risk term changed ten proposed contacts. Replacing the [V143 critic](BRAKE_POLICY.md) with V138 changed two. These are separate comparisons that hold the other charges fixed. The planner predicted 12.86 breach events across 287 issued contacts after the probe. Eight occurred. Mean absolute peak error was 2.39 mm, yet the largest crossing exceeded its forecast by more than 18 mm.

**Rotation.** In the [matched test](BRAKE_WORLD.md) only the 31 V144 layouts that reached push five supplied a complete four-command window. V139 and [V142](BRAKE_SPIN.md) started from the same post-probe observation and forecast the same executed sequence without further images. Mean error fell from 15.77° to 14.93°. The reduction was 0.85° with a 95% interval of [−0.34°, +2.02°]. The V142 mean has a 95% upper bound of **19.78°**, well above the 10° gate. [Restarting from RGB-D](../reference/brake/uncertainty.json) before pushes three, four or five gave 7.94°, 5.20° and 2.58° on those same endpoints at progressively shorter horizons.

## Recount the trials

The [GPU replay](../reference/brake/scores/replay.json) reconstructed 1,198 decisions, 734 approach checks and 7,319 feedback updates over 276 trial records, including 4,197 auxiliary views. Counting each shared probe once gives 842 executed strokes and 533,967 physics ticks across the paired and component tests. The 12 qualification starts are separate.

Download the [portable review](../examples/v144-review.zip). Use Python 3.10 or later and choose a new CSV filename.

```bash
python -I -S v144-review.zip --csv v144-pairs.csv
```

The following example recounts joint outcomes, layouts with shorter requests, and changes to the proposed recovery action.

```python
import csv

with open("v144-pairs.csv", encoding="utf8", newline="") as stream:
    rows = list(csv.DictReader(stream))

assert len(rows) == len({r["full_probe_sha256"] for r in rows}) == 108
assert all(r["v140_probe_sha256"] == r["full_probe_sha256"] for r in rows)
for arm in ("v140", "full"):
    passes = sum(float(r[arm+"_final_mm"]) <= 10 and float(r[arm+"_peak_mm"]) <= 20
                 for r in rows)
    print(arm, passes)

trimmed = sum(any(int(r[f"full_push{k}_brake_trimmed"] or 0) > 0 for k in range(2, 6))
              for r in rows)
changed = sum(r[f"full_push{k}_recovery_changed"] == "True"
              for r in rows for k in range(2, 6))
options = [int(r[f"full_push{k}_recovery_choices"]) for r in rows
           for k in range(2, 6) if r[f"full_push{k}_recovery_active"] == "True"]
print(trimmed, changed, len(options), sum(n >= 2 for n in options))

leads = []
for r in rows:
    k = r["full_first_breach_push"]
    if k and (lead := r[f"full_push{k}_brake_lead_ticks"]):
        leads.append(int(lead))
print(sorted(leads))
```

The archive checks the published measurements and control decisions. Follow [the complete instructions](BRAKE_CONTROL.md) to rerun image registration, reconstruct the planning and servo outputs and inspect the physical traces. Rebuild the figures with `python -B -m brake_lab.score_figure reference/brake`.

[Paired scores](../reference/brake/scores/paired.json) · [Ablations](../reference/brake/scores/ablate.json) · [Summary](../reference/brake/scores/summary.json) · [Capture digests](../reference/brake/scores/sources.json) · [Replay](../reference/brake/scores/replay.json) · [Promotion](../reference/brake/promotion.json)
