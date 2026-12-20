# V47–V48 · What happens when the planner looks backward from the goal?

[Starter ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/franka-starter.zip) · [Protocol](RETURN_PROTOCOL.md) · [Paired scores](../reference/return/scores/paired.json) · [Ablations](../reference/return/scores/ablate.json) · [Failure analysis](../reference/return/scores/diagnostic.json)

**Keep V46 as the stronger placement baseline.** On the same 104 new layouts, V48 passed 33 and V46 passed 46. V48's search p95 was **103.36 ms**, below 120 ms. The 55% success target required 58 passes. Both versions used the same five-push budget including a probe, the same overhead RGB-D pipeline and the same displacement limits.

![Joint and intermediate outcomes, ablations and planning time](../reference/return/franka.png)

## Watch the first pair in each group

[High friction](../reference/return/high-pair.mp4) shows an obstacle move followed by a detour. V48 ended 3.93 mm from the goal with 16.65 mm peak neighbor drift. [Low friction](../reference/return/low-pair.mp4) shows why a hit can still fail. The target ended 6.43 mm from the goal, but a neighbor reached **20.20 mm**, just over the limit. The studio frames are rendered in Isaac Sim. Overlays show measured motion, the latest available RGB-D image and forecasts. Adaptation gain displays the fraction of the available correction that was applied. The largest proposed travel increment is 9 mm.

Open the [offline comparison](../reference/return/inspect.html) locally to inspect all trials. The replay displays the predicted final miss of the best feasible reviewed queue. It cannot tell whether an alternative would have succeeded physically.

## Why use backward planning?

In [V46](PASSAGE.md), a larger offline search found no feasible predicted hit in 29 selected final-push failures. We therefore tested whether working back from the goal could provide a useful cost for the earlier pushes.

* **Backward reachability.** The [field](../return_lab/backward.py) samples four centers within the goal disk and 24 target yaws. It computes tile overlap at those poses with the measured neighbors and with the nearest neighbor moved outward within its allowance. A backward minimum-cost update over bounded yaw changes propagates terminal costs through the remaining actions. A friction-dependent travel radius penalizes poses outside the estimated return region. The planner scores predicted first contacts and generates intermediate waypoints from a low-cost target pose. This is an approximate planning heuristic. Its lower-dimensional model cannot certify reachability.
* **Counterfactual learning.** [V47 training](RETURN_LEARNING.md) used 537 executed actions and 688 feasible unexecuted alternatives from 72 training layouts. Of those alternatives, 397 came from failed episodes. The alternatives receive lower-weight model targets. All controllers and actions on a layout stay together across the training, validation and historical test partitions. The [frozen transfer audit](../reference/return/learning/transfer.json) used 308 eligible V46 actions on 100 of the new layouts. Branch training reduced joint Brier loss from 0.16821 to 0.16595 against the executed-only model, but increased undershoot loss by 0.00302. All 104 main layouts count toward physical success.
* **Physical counterfactuals.** We also ran [16 additional Isaac Sim replays](RETURN_FORKS.md) on eight historical training failures. Four pairs reproduced their pre-action state closely enough for comparison. Two alternatives gave a clear immediate gain. None of those observations changed the frozen planner.
* **High-friction control.** [The controller](../return_lab/planner.py) estimates friction from observed contact history. A clipped gain rises from zero at 0.28 to one at 0.43. Higher estimates increase proposed travel, reduce lateral lever arms and raise the cost of delayed progress. The first post-probe gain exceeded 0.5 on 26/51 high-friction searches and 1/52 low-friction searches. Mean inferred friction was 0.351 in the high group (configured 0.477) and 0.250 in the low group (configured 0.187). This compression limits adaptation.
* **Verification.** The full solver checks the first through last planned pushes under five material hypotheses and rejects forecasts with a peak above 20 mm. Only the first push is executed. In-stroke visual corrections use the [V46 trigger](../passage_lab/servo.py) at simulated 7.5 or 15 Hz. V48 also changes proposal counts and shortlists. The main comparison measures the complete controller change.

## Where did the regressions appear?

| Measure | V46 | V48 |
|---|---:|---:|
| Low friction | 21/52 | 16/52 |
| High friction | 25/52 | 17/52 |
| Joint passes | 46/104 | 33/104 |
| Target within 10 mm | 47 | 37 |
| Neighbor crossed 20 mm at any tick | 17 | 18 |
| Final undershoot above 10 mm | 36 | 47 |
| Mean target error | 24.71 mm | 28.47 mm |
| Searches at or above 120 ms | 8/316 | 3/307 |
| Search p95 | 114.36 ms | 103.36 ms |

Both controllers passed 26 layouts, only V46 passed 20, only V48 passed 7 and neither passed 51. The change was −12.5 percentage points, with a paired 95% interval of [−22.1, −2.9] points and exact McNemar p = 0.019. The paired p95 reduction was 11.00 ms [4.73, 15.49]. Timing covers CPU planning and logging, excluding sensing, rendering and execution. Controllers ran in a fixed order with both friction groups running concurrently. These are host-specific measurements.

After three pushes the mean positive axial shortfall was **36.67 mm for V46 and 29.43 mm for V48** across all layouts, holding early stops at their last position. After four it was 24.01 and 23.37 mm. Earlier forward progress did not ensure a good final approach.

Among the trials still pending after executing four pushes, V46 had 16/50 with a feasible predicted hit and finished 14 successfully. V48 had 7/49 with such a forecast and finished only 2 successfully. The two groups contain different layouts. Of the 20 matched wins lost by V48, eight breached the drift constraint, four stopped after a failed search, six had no predicted final hit and two missed after predicting a hit. The next test should preserve more late-stage contact alternatives, check their value on held-out training failures, then evaluate on fresh layouts.

## Separate component tests

| Intervention | Joint passes | Breaches | Undershoots | Mean miss |
|---|---:|---:|---:|---:|
| Disable backward scoring and guides | 7/12 | 0 | 4 | 14.16 mm |
| Train on executed actions alone | 5/12 | 1 | 5 | 19.15 mm |
| Disable friction gain | 6/12 | 2 | 5 | 18.34 mm |
| Full V48 | 6/12 | 2 | 5 | 19.07 mm |

The backward intervention removes the extra guide rays along with the cost. The remaining proposal and verification budgets differ from V46. Twelve matched layouts give limited evidence about individual components. These 48 trials do not enter the primary scores.

## Does angular momentum consistency help?

[Six recurrent model fits](RETURN_LONG.md) ran for 6,480 updates in total. In eight fresh 84-second free-body worlds, the 120 Hz velocity-based check reduced repeated-impact momentum error from 0.1143 to 0.1017 mN·m·s. Holding the predicted pose fixed after one second reached 0.0950. Repeated-impact angle error fell from 97.37° to 96.23°, with a confidence interval spanning zero. Overall angle error rose from 93.52° to 94.41°. The memory filter accounted for most of the change. The experimental rotation heads ran separately from the online Franka solver. On Franka strokes with consecutive inter-object contacts, one-step rotation error was 3.74° for V46 and 3.80° for V48.

## Verify and reproduce

The [starter experiment](../examples/franka/README.md) needs only Python. A full replay also needs the project dependencies and a C++17 g++ compiler on PATH. The archive passed physical scoring and sensor replay of 1,135 decisions and 2,065 visual feedback updates across the primary and ablation studies. That count excludes the historical interventions.

```powershell
python -m return_lab.score reference/return
python -m return_lab.replay reference/return
python -m return_lab.diagnose reference/return
python -m return_lab.learn_transfer reference/return
python -m return_lab.fork_score reference/return/forks
python -m return_lab.inspect_pairs reference/return
python -m tools.return_starter
```

To acquire fresh runs, use a new output directory. Studio recording is enabled for the first V48 run per cohort. FFmpeg is required to assemble videos. The sequential example can produce different timings from the original parallel collection.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/return/learning/weights.npz'
$root = 'runs/v48-replication'
foreach ($split in 'low','high') {
    & $sim -B -u return_franka.py --out "$root/paired/$split" --model $model --split $split --renders 6 --studio
    & $sim -B -u return_franka.py --out "$root/ablate/$split" --model $model --split $split --renders 6 --ablate
    python -m tools.return_video $root "$root/paired/$split" $split
}
python -m return_lab.score $root --publish
python -m return_lab.diagnose $root --publish
```
