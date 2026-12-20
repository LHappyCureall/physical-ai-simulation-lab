# V50 · Can Franka explore with fewer changes to the controller?

[V46 baseline](PASSAGE.md) · [V49 experiment](SELF_LEARNING.md) · [V50 policy](../continual_lab/explore.py) · [Recorded results](../reference/continual/explore/scores.json)

Franka collected **37 new RGB-D training labels in 16 layouts**. The agent changed five V46 target commands. In eight separate validation layouts, a frozen correction reduced the mean one-step XY error from 4.94 to 4.80 mm. Rotation error was nearly unchanged. Both paired uncertainty intervals include zero. The experiment supports keeping V46 as the control baseline while testing learned corrections separately.

## What happened in Isaac Sim?

Two sessions ran in Isaac Sim 6.2.0-rc.14 with PhysX at 240 Hz. Each used eight exploration layouts, then froze its own weights for four validation layouts. Each episode allowed five pushes including the initial probe. The agent kept all V46 probe and obstacle decisions. After the probe, it could change a target push only during exploration.

| Surface | Exploration seed | Choices with alternatives | Changes | RGB-D labels | Lower weight | Validation seed | Validation target pushes |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Low friction](../reference/continual/explore/low/) | 50062 | 10 | 3 | 23 | 8 | 50072 | 8 |
| [High friction](../reference/continual/explore/high/) | 50063 | 5 | 2 | 14 | 6 | 50073 | 13 |

The 62 exploration pushes included 16 probes and nine obstacle moves. The other 37 targeted the object of interest, with target–neighbor contact in 36. The validation set comprised 31 pushes, including eight probes and two obstacle moves. There were 105 planning decisions, including early stops, and 190 in-push visual feedback updates across both phases.

**Placement remained difficult.** A joint success requires a final target miss of at most 10 mm and no neighbor drifting more than 20 mm from reset at any physics tick. Exploration passed 3/16 layouts and exceeded the drift limit in three. V46 control passed 4/8 validation layouts and exceeded the limit in one. These groups used different layouts, so their success counts cannot isolate the effect of exploration.

- In [low 000](../reference/continual/explore/low/explore-000.json), the agent switched from finalist 3 to 2 on push four and from 0 to 1 on push five. Each switch cost less than 1 mm in predicted queue cost. The target finished 22.63 mm from the goal.
- In [high 005](../reference/continual/explore/high/explore-005.json), Franka kept V46's original actions. The third push moved a neighbor. The planner predicted a peak of 18.90 mm, but measured drift reached 44.00 mm and the tracker lost a neighbor. The run stopped and remains in the failure count.

## Did the updated predictor help?

Both models forecast the same 21 validation target pushes before execution. Only V46 controlled the arm. Position uses planar distance. Rotation uses the full SO(3) angle, including tilt that a yaw correction cannot remove.

| Error | V46 | Frozen correction | Mean reduction and paired 95% interval | Layouts improved |
|---|---:|---:|---:|---:|
| XY | 4.939 mm | 4.801 mm | +0.138 [−0.355, +0.720] mm | 4/8 |
| Rotation | 5.775° | 5.766° | +0.009 [−0.486, +0.678]° | 4/8 |

A positive reduction favors the correction. Each eligible push receives equal weight. The bootstrap resamples whole layouts within each surface 5,000 times with seed 49087. Low-friction rotation error decreased by 0.201°, while high-friction rotation error increased by 0.110°. Four layouts per surface leave considerable uncertainty.

During exploration the predictions made before each new observation changed from 3.910 to 3.927 mm and from 5.379° to 5.282°. Those same pushes supplied training labels. Their settled camera estimates differed from simulator poses by an average of 0.041 mm in XYZ and 0.034° in rotation. This is a favorable synthetic scene with familiar shapes and a fixed overhead camera.

**Data split.** The [runner](../continual_lab/explore_arm.py) writes labels, weights and hashes before validation, makes the learner read-only and leaves V46's within-episode material estimation active. The eight files named `test-*` per modality across both surfaces have `test_role = validation` in their manifests. They support later model selection. Any final deployment test requires new layouts. The audit checks reset centers and goals rounded to seven decimals against the V38–V49 schedules and all 24 V50 layouts.

## How does the agent decide?

V46 supplies its feasible candidate queues and a baseline choice. V50 always keeps that choice available. A replacement must target the same object. In addition to V46's 20 mm predicted displacement screen, it must pass these limits relative to the baseline.

| Limit on a replacement | More than one push left | One push left |
|---|---:|---:|
| Additional queue cost | 7 mm | 2 mm |
| Additional predicted miss after the first push | 12 mm | 2 mm |
| Predicted peak drift across the queue | At most 18 mm and at most 3 mm above baseline | Same |

On the final push, a V46 predicted hit mass of at least 0.5 locks the baseline. For duplicate first commands the agent retains the cheapest admissible continuation. It ranks the distinct commands by

```text
log(1 + xᵀ A⁻¹ x) + 0.012 min(σ, 6)
− 8 Δcost − 0.006 Δmiss − 0.005 max(0, Δpeak)
```

The first term rewards information about under-sampled features. Material disagreement σ, the change in first-push miss and extra peak drift use millimeters. Additional queue cost uses meters. The miss term compares the corrected candidate forecast to the original V46 winner's forecast.

As a separate offline check, the [audit](../continual_lab/explore_score.py) also ranks the 40 recorded V49 target decisions, updating from the actual V49 observations in their historical order. V49 offered 32 opportunities and changed 15 commands. V50 would offer 12 and change five on those same candidate sets. The replay establishes that the new rule intervenes less often. Unexecuted actions have no measured outcomes and the replay cannot estimate their placement success.

## What is learned from each push?

The [seven V49 features](../discovery_lab/model.py) describe stroke length, predicted travel along and across the push, predicted yaw change, offset and neighbor motion, plus a constant. Each surface starts with `A = 16 I` and `B = 0`. The camera supplies the settled target's forward, lateral and wrapped yaw errors relative to the original V46 forecast. Missing target poses, probes and obstacle moves produce no updates. Simulator poses supply scoring references only.

With correction scales `c = (5 mm, 5 mm, 6°)`, the update reduces the influence of a large residual.

```text
W = solve(A, B)
w = 1 / max(1, ‖(y − xᵀ W) / c‖₂)
A ← A + w x xᵀ
B ← B + w x clip(y, −2c, 2c)ᵀ
```

Predicted corrections are clipped at ±c. In the JSON plans, `predicted[0]` holds the original V46 forecast for the chosen command, `horizon.body` identifies the planned object, and `visual_model.pose` holds the separate pre-execution correction. The V46 visual servo uses the original trajectory throughout. The NPZ files include RGB-D frames, registered `observed` poses, `ticks`, actions, arm motion, contacts and simulator states. Each [low](../reference/continual/explore/low/labels.json) and [high](../reference/continual/explore/high/labels.json) label includes its applied weight.

## Reproduce

Run from the repository root with the [analysis dependencies](../requirements-world.txt) and a C++17 compiler available as g++. The audit checks the recording hashes, reconstructs camera poses, commands, feedback and updates, then compares the recomputed report to the stored scores.

```powershell
python -m unittest discover -s tests -p 'test_continual_explore*.py'
python -m continual_lab.explore_score reference/continual/explore
```

For a fresh run, set the local Isaac Sim launcher path and use a new destination. The analysis step also reads the V49 archive for the historical comparison.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/continual-new/explore'
$model = 'reference/passage/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim -B -u continual_explore.py --out "$root/$split" --model $model --split $split --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Collection failed for $split" }
}
python -m continual_lab.explore_score $root --publish
python -m continual_lab.explore_score $root
```
