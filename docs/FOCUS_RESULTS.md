# V132 · Comparing Franka controllers after the same first push

[Project page](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html) · [Video](FOCUS_VIDEO.md) · [Controller](FOCUS_CONTROL.md) · [Policy learning](FOCUS_POLICY.md) · [Rotation forecasts](FOCUS_WORLD.md) · [Offline review](#recount-the-trials)

**V132 finished 59 of 108 layouts successfully (54.63%). V128 finished 66 (61.11%).** The second camera recovered 3,147 missing poses across approaches and pushes. Planning P95 fell from 96.63 to 80.69 ms. The new controller still missed the 80 ms target and needed 23 more passes to exceed 75%. The deployment policy stays at **V46**.

Across 42 four-step sequences, the model expected 7.81 rotation errors over 30°. Eight occurred. Its mean error of **16.51°** still exceeded the 10° target.

## What does a pair control for?

Repeating the first push on [24 historical layouts](FOCUS_PROBE.md) left corresponding bodies as much as **2.75 mm** apart. A camera can measure that difference without removing it. V132 changes how the experiment starts. On each new layout, Franka executes the probe once, parks and acquires three overhead RGB-D frames without advancing physics. Both controllers plan the probe independently on the same initial image and must agree with the executed command.

The [runner](../focus_lab/arm.py) restores measured object transforms and velocities, robot joints and drive targets before each continuation. V128 uses the first post-probe frame. V132 can combine all three. Each arm then acts on its own fresh measurements for up to four more pushes. The [audit](../focus_lab/score_trace.py) checks the restored state and hashes the common object and arm histories, probe action, impulses, phase clock and camera inputs. The comparison conditions on the realized probe. Later contacts can still diverge, and V128 always runs first.

The [test schedule](../focus_lab/robot.py) assigns 27 new layouts to each of Low, High, West and East. West and East rotate the goal and neighbors in opposite directions about the target. The same seven controllers share **12 additional layouts** for ablations. An earlier 12-layout qualification panel stays separate. The [training records](FOCUS_TRAINING.md) and [frozen inputs](../reference/focus/freeze.json) predate these evaluations.

A joint pass requires the yellow target to finish within **10 mm** of its goal while both neighbors stay within **20 mm** of their starting positions throughout. The scorer uses unrounded horizontal distances at 240 Hz, including descent, withdrawals, lift and settling. A neighbor that drifts too far and returns still fails the test. The five-push limit includes the probe.

## Where did the controllers disagree?

| Family | V128 passes / 27 | V132 passes / 27 | Gained | Lost | V128 breaches | V132 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 15 | 9 | 0 | 6 | 3 | 2 |
| High | 16 | 14 | 2 | 4 | 5 | 6 |
| West | 24 | 22 | 0 | 2 | 1 | 2 |
| East | 11 | 14 | 5 | 2 | 5 | 5 |

Both controllers passed 52 layouts and failed 35. V132 gained seven and lost 14. The paired change was **−6.48 percentage points** with a 95% interval of [−13.89, +0.95] points. The [analysis](../focus_lab/score.py) resampled 27 whole pairs per family 5,000 times with seed 15137. An exact two-sided McNemar test on 21 discordant pairs gives *p* = 0.189. The observed decline is compatible with substantial losses or a small gain on new layouts.

![The 108 paired outcomes, separate component tests and planning P95 by decision](../reference/focus/franka.png)

| Measure | V128 | V132 |
|---|---:|---:|
| Missed goal only | 28 | 34 |
| Neighbor breach only | 2 | 2 |
| Failed both conditions | 12 | 13 |
| Mean final target error | 12.74 mm | 12.85 mm |
| Mean absolute error across the goal direction | 8.82 mm | 8.29 mm |
| Mean absolute error along the goal direction | 7.41 mm | 8.04 mm |
| Mean peak neighbor drift | 14.65 mm | 14.91 mm |

The [failure diagnosis](../reference/focus/diagnosis.json) assigns a breach first, then checks the larger component of the remaining target error. Of the 14 losses, six missed laterally, four exceeded the drift limit, two fell short and two overshot. During V132 runs, seven of the 15 first drift crossings occurred on push two. Across all pushes, 13 happened during horizontal motion and two during lift.

## How much faster was the second decision?

| Decision | V128 calls | V132 calls | V128 P95 | V132 P95 | V128 ≥80 ms | V132 ≥80 ms |
|---|---:|---:|---:|---:|---:|---:|
| Probe | 108 | 108 | 41.51 ms | 43.23 ms | 0 | 0 |
| Second | 108 | 108 | 111.21 ms | 95.68 ms | 53 | 13 |
| Third | 107 | 108 | 97.15 ms | 85.96 ms | 20 | 8 |
| Fourth | 92 | 93 | 87.63 ms | 76.50 ms | 12 | 4 |
| Fifth | 65 | 63 | 83.58 ms | 70.13 ms | 6 | 0 |
| All decisions | 480 | 480 | 96.63 ms | 80.69 ms | 91 | 25 |

The planner evaluated 88.69 candidates on average at decision two under V128 and 87.88 under V132. The [new search](FOCUS_POLICY.md) avoids a redundant rotation review. Timing includes planning the probe, stop decisions, encoder checks and any replanning. Rendering, image registration, feedback updates and physical travel are separate.

The pooled P95 reduction was **15.95 ms** [8.81, 20.26] in the main bootstrap. A [separate timing check](../focus_lab/diagnosis.py) used 4,000 paired resamples to isolate decision two. Its P95 fell by 15.53 ms [1.75, 34.63]. The 13 slow V132 second decisions all came from Low and High, the first two families run. Machine load, scene and order could each affect these wall times.

## What did the cameras recover?

Across 324 object poses immediately after the probe, combining three exposures reduced horizontal position error from 0.215 to 0.188 mm at P95. The largest change to any estimate was 0.133 mm. Both arms shared the same physical motion through that point. The new experiment isolates registration error from the [variation between repeated physical pushes](FOCUS_PROBE.md).

![A partly occluded target on Low 009 and the extra poses recovered in V132](../reference/focus/overview.png)

The counts below compare the overhead fits with the combined estimates **at the same V132 timestamps**. A recovered pose is one missing overhead that passed the oblique camera's registration and displacement checks.

| Measurement | Descent | Servo |
|---|---:|---:|
| Frames | 308 | 3,022 |
| Oblique views requested | 248 | 1,650 |
| Additional body poses | 339 | 2,808 |
| Additional target poses | 33 | 784 |
| Frames with all three poses, overhead | 60 | 216 |
| Frames with all three poses, combined | 290 | 1,758 |
| Frames still missing every pose | 0 | 240 |
| Recovered position error P95 | 0.77 mm | 0.72 mm |
| Recovered orientation error P95 | 0.36° | 0.33° |
| Image processing P95 | 42.72 ms | 43.52 ms |

At [Low 012](../reference/focus/paired/low/full-012.npz), the oblique camera accepted a red-neighbor pose with **13.88 mm and 89.91° error** at tick 1585 during push three. This was the only recovered servo pose above 3 mm or 5°. The target missed by 17.42 mm on that layout. Establishing whether the false pose contributed would require rerunning that branch. The image processing clock includes feedback during servo updates. Its P95 exceeds the 33.3 ms period of a requested 30 Hz update, so the simulation does not establish a 30 Hz wall-clock servo loop.

V128 withdrew nine times and went on to push in five of those cases. V132 withdrew twice and selected replacement pushes both times. Neither controller registered a descent contact above the scoring threshold.

## Did the fine servo intervene?

The [servo audit](../focus_lab/score_trace.py) recomputed the inherited command at each V132 feedback tick, using the actual visual measurements and the previous requested offset. The new controller changed **223 of 3,022 requests** on 139 pushes across 88 layouts. Of those changes, 210 had a lateral component, 41 requested more forward travel and 44 requested less. A single change can affect both axes. The median setpoint change was 1.30 mm and the P95 was 3.37 mm. These comparisons hold the past fixed. Only another physical continuation can show where a different request would lead.

## What did the physical ablations show?

Each policy ran once on each of the same 12 extra layouts. These trials follow fresh simulated continuations of shared probes. All six removals keep the V128 approach safeguards.

| Policy | Passes / 12 | Breaches | Second P95 | All-call P95 |
|---|---:|---:|---:|---:|
| One post-probe image | 6 | 2 | 89.00 ms | 76.57 ms |
| Earlier search and rotation pass | 8 | 1 | 87.94 ms | 77.59 ms |
| Overhead view only | 7 | 2 | 71.96 ms | 67.24 ms |
| Earlier servo | 7 | 1 | 74.16 ms | 62.98 ms |
| V127 rotation forecast | 8 | 1 | 70.32 ms | 64.94 ms |
| V126 policy fees | 6 | 3 | 68.45 ms | 69.16 ms |
| **Full V132** | **8** | **1** | **70.47 ms** | **69.97 ms** |

Each removal passed either the same layouts as full V132 or a subset with one or two fewer passes. The sample is small and all policies ran in a fixed order. In a [separate review of policy choices](FOCUS_EFFECTS.md), we removed just the V130 increment while keeping each primary V132 shortlist fixed. The learned adjustment applied to 201 of the 307 reviews and changed three proposed choices. The experiment measures sensitivity to the fee at the decision point. It cannot infer the reward of an unexecuted choice.

## Did the model anticipate large rotations?

Only 42 V132 layouts executed four commands after the probe. The [matched forecast](FOCUS_WORLD.md) starts from the same observed prefix for both models and uses these same commands. Each model assigns a probability that its endpoint orientation error will exceed 30°. V127 expected 3.63 such events and V131 expected 7.81. Each incurred eight. The Brier score fell from 0.1591 to 0.1350. The average predicted 90% radius widened from 46.64° to 61.23°, covering 41 of 42 endpoints under V131.

Mean four-step orientation error rose from 16.28° to **16.51°**. V131 had a median error of 9.07° and a P95 of 50.95°. The 95% interval for the mean was [12.31°, 21.00°]. The upper bound must fall below 10° on at least 30 complete sequences to qualify. The [earlier 12-layout panel](../reference/focus/gate/results.json) favored V132 with eight passes versus five for V128 and a planning P95 of 71.70 ms. Independent success, drift, timing and rotation all failed the [promotion criteria](../focus_lab/criteria.py).

## Where should we test next?

Of 107 pairs where both controllers executed push two, only eight differed by more than 1 mm at either end of the commanded path. On 64 layouts the first such difference appeared at push three. Those layouts contained eight of the 14 losses. This comparison ignores duration, servo offsets and unmatched extra pushes.

The next test should restore the same state immediately before push three on those eight losses and the three gains in the same group. Repeating the contact choice and the servo change separately, with randomized execution order, would help distinguish a poor contact from a poor correction during the push.

## Recount the trials

Download the [offline package](../examples/v132-review.zip) and run it with Python 3.10 or newer. The optional CSV export needs an unused filename.

```bash
python -I -S examples/v132-review.zip --csv v132-pairs.csv
```

Each CSV row contains both controllers on the same layout. This check recounts joint passes, slow second decisions and target poses recovered by the oblique camera during servo feedback.

```python
import csv

with open("v132-pairs.csv", encoding="utf8", newline="") as stream:
    rows = list(csv.DictReader(stream))

assert len(rows) == len({r["full_probe_sha256"] for r in rows}) == 108
assert all(r["v128_probe_sha256"] == r["full_probe_sha256"] for r in rows)
for arm in ("v128", "full"):
    passed = sum(float(r[arm+"_final_mm"]) <= 10 and float(r[arm+"_peak_mm"]) <= 20
                 for r in rows)
    slow = sum(float(r[arm+"_call2_ms"] or 0) >= 80 for r in rows)
    recovered = sum(int(r[arm+"_servo_targets_recovered"]) for r in rows)
    print(arm, passed, slow, recovered)
```

Across 216 paired and 84 ablation continuations the scorer counted 1,133 pushes and 716,791 physics ticks. Those totals include 180 repeated copies of the 120 shared probes. Counting each physical probe once gives **953 executed pushes and 602,151 ticks**. The largest absolute component difference after restoring the recorded object states was 1.79 × 10⁻⁷ in their native units.

The [portable recount](../focus_lab/score_report.py) works from published measurements. The [physical audit](../focus_lab/score.py) checks the original 240 Hz arrays, shared probe digests and camera measurements. The [sensor replay](../focus_lab/score_replay.py) reproduced all **1,331 decisions**, including stops, from recorded inputs. Its [coverage check](../reference/focus/scores/replay.json) matched 844 approach checks, 8,151 servo updates and 3,026 oblique views. Recreate the figures with `python -B -m focus_lab.score_figure reference/focus` after checking the data.

[Paired records](../reference/focus/scores/paired.json) · [Ablations](../reference/focus/scores/ablate.json) · [Summary](../reference/focus/scores/summary.json) · [Raw file digests](../reference/focus/scores/sources.json) · [Reproduce in Isaac Sim](FOCUS_CONTROL.md)
