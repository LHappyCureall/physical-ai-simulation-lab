# V121–V124 · Can Franka avoid an early collision?

[Interactive trials](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#trials) · [Results](GUARD_RESULTS.md) · [Learning](GUARD_LEARNING.md) · [Rotation](GUARD_WORLD.md) · [Films](GUARD_VIDEO.md)

Ten of the 15 [V120](FINALE_RESULTS.md) neighbor breaches happened before the fourth push. A good terminal plan cannot undo a violation that happened two strokes earlier. This study moves a decision about drift risk forward to the second and third contacts. Both arms have five pushes including a common probe. They retain the [V120 two-contact finish](FINALE_CONTROL.md), 20 mm predicted drift limit and a final tolerance of 10 mm.

## V121 · How the early guard works

1. The camera measures poses after each stroke. The planner estimates material response from completed actions and hand impulses. Candidate generation still uses a GPU screen, the remaining-budget model and a Newton–Krylov verifier with five material hypotheses.
2. On pushes two and three, [the early model](../guard_lab/early.py) evaluates the feasible and rejected contacts. It uses geometry, hypothesized motion, current drift and predicted first endpoints. It estimates the risk of exceeding 20 mm during this action, peak drift and discounted reward. A policy adjustment learns from pairs of executed actions.
3. The [planner](../guard_lab/planner.py) changes each queue's cost by at most 16 mm. This enters the ranking before the angular and lateral refinements. It never makes a rejected trajectory admissible. The previous terminal and tilt costs remain active. Commands are re-evaluated after each observation.
4. A selected action with estimated breach risk at least 20% or peak drift at least 17 mm receives 30 Hz RGB-D feedback. Other contacts keep the previous adaptive sensor rule. A warning can change the control response even if the existing policy already requests 30 Hz.

[ApproachGuard](../guard_lab/servo.py) compares consecutive visible neighbor positions to the original reset. During a push, a neighbor at least 12 mm away and still moving outward by 0.4 mm per observation triggers a two-frame projection. Growth per frame is capped at 4 mm. When the projection passes 15 mm, the controller requests an axial retreat at 90% of the excess up to 6 mm. The total offset remains within 10 mm. Missing observations cannot trigger this extra correction. During lift the previous guard limits axial motion. Physics truth is reserved for historical training and scoring.

### Where a warning arrived too late

In [High 001](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#tipEvent) the red neighbor crossed 20 mm during descent at tick 2107. It tilted 45° at tick 2119. The commanded horizontal push began at tick 2149, 125 ms after the tipping event. The controller predicted a 19.86 mm bound and observed a 52.54 mm peak in the physics trace. The final RGB-D observation lacked a valid pose for the red neighbor. Increasing the camera rate during horizontal motion cannot catch an earlier event in this trajectory. A direct follow-up is a swept-volume check for paddle descent and measurements before contact.

The [threshold slider](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#thresholds) counts recorded alarms on a fixed set of 201 pushes. At 20% risk or 17 mm predicted drift, 16 warnings identified one of 13 early breaches. All 13 incidents occurred with [30 Hz feedback](GUARD_RESULTS.md#check-the-last-camera-frame). Ten first crossed during a horizontal push and three during lift. Lowering just the risk threshold to 5% would flag all 13 with 75 warnings. This is a post hoc calculation. It cannot tell us which contacts would have succeeded after executing a different policy. Testing a new threshold requires fresh trials.

## V122 · Why run a second action at a recorded state?

Comparing different policies after two independently executed pushes confounds action choice with how the arm arrived there. The [selector](../guard_lab/branches.py) uses the first 22 V120 training indices per family. It rejects starts where drift already exceeded 20 mm. An alternative must be verified and change at least one paddle coordinate by 4 mm or more. It favors a difference in the predicted object endpoints, a different tool stroke and more spare clearance. Higher original cost reduces its score. Within each family the selector prefers early breaches, then other failures, keeping one decision per layout. Historical outcome information is used to sample difficult training starts. Alternative outcomes are unknown during selection.

We [restore](../guard_lab/checkpoint.py) all three poses, linear velocities and angular velocities after one or two earlier strokes. The simulator starts with Franka parked, fresh RGB-D and new contact caches. One execution uses the stored choice. A second uses the selected alternative from the same verified candidate set. V120 replans later contacts from the resulting observations. The [audit](../reference/guard/checkpoints/audit.json) compares both starting states to the archived state, requires agreement within 0.01 mm and 0.01° and bounds absolute velocity component errors by 0.00001 in SI units. The original prefix is included when counting elapsed pushes, drift and reward. These trials test two continuations at a measured state. They cannot recover the original solver memory.

## V123 · Which angular predictor enters planning?

The [specialist](GUARD_WORLD.md) uses earlier angular predictions, geometric features and recurrent memory. Training replays large historical errors. The reference predictor is V119. On the same V124 commands, both predictors start from the same observation and run without intermediate corrections. A separate diagnostic restarts from later observations, which shortens the horizon. The angular warning can affect ranking and sensor frequency. The new ordinal tilt probabilities are evaluated separately. The older V120 tilt cost still governs decisions.

## V124 · Independent design

The [schedule](../guard_lab/robot.py) checks initial layout overlap with V38–V120. Shape families are familiar. The friction, combinations and initial layouts differ. Two additional lanes rotate the neighbor and goal offsets about the target center.

| Family | Target, red, green IDs | Friction | Lane angle (rad) | Pairs |
|---|---|---:|---:|---:|
| Low | 107, 4, 10 | 0.253 | 0 | 27 |
| High | 100, 2, 54 | 0.456 | 0 | 27 |
| West | 105, 9, 4 | 0.341 | −0.14 | 27 |
| East | 103, 11, 2 | 0.393 | +0.14 | 27 |

The paired run executes V120 first and V124 second on each of 108 new starts. Both use up to 12 CPU workers and GPU screening. Timings include synchronized planning, failed searches and the short retry, excluding model loading, rendering, image processing and arm execution. The scorer checks each neighbor's horizontal displacement from reset at 240 Hz throughout approach, descent, push, lift, park and settling. The 45° tilt threshold is a separate diagnostic.

On 12 other layouts five physical policies isolate changes. The smaller panel can reveal a different choice on a particular start. Repeated studies are needed for small changes in success rate.

| Mode | What changes relative to full V124 |
|---|---|
| `noearly` | Disable the early fee, its alarm and new braking. Keep V116 reachability and V120 terminal planning. |
| `nopair` | Remove the paired policy adjustment, retaining the shared critic and alarm. |
| `nospin` | Substitute V119 angular forecasts. |
| `fixed` | Use a fixed base shortlist with the inherited feasibility reserve. |
| `full` | Use all changes. |

The [freeze record](../reference/guard/freeze.json) precedes a separate 12-layout qualification. The [promotion rule](../guard_lab/criteria.py) requires at least six passes there and at least as many as V120. It requires at least 82 of 108 primary passes and a gain over V120. Neither panel may add a drift breach or reach 80 ms planning P95. The three critic and three policy updates must avoid rollback. At least 30 four-step trajectories and a 95% upper bound below 10° are required. The [selector](../guard_lab/promotion.py) verifies source files, models and reports, retaining V46 if any required check fails.

## Reproduction

For a portable recount download [the offline archive](../examples/v124-review.zip) and run `python -I -S v124-review.zip`. For full verification, use the [repository setup](../CONTRIBUTING.md), the native C++17 verifier, PyTorch and CUDA. The experiments used Windows, an RTX 4090 and Isaac Sim 6.2.0-rc.14. Run from the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'reference/guard'
python -B -m unittest discover -s tests -p 'test_guard*.py'
python -B -m guard_lab.checkpoint
python -B -m guard_lab.early_train
python -B -m guard_lab.spin_windows
python -B -m guard_lab.spin_fit
python -B -m guard_lab.freeze
python -B -m guard_lab.score $root
python -B -m guard_lab.score_rollout $root
python -B -m guard_lab.score_replay $root --workers 1
python -B -m guard_lab.early_audit
python -B -m guard_lab.release
python -B -m guard_lab.spin_audit
python -B -m guard_lab.promotion
```

To collect a fresh panel with the published weights, set the simulator path and use a new destination. This run is independent of the published sensor data. The planning times and contacts can vary.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new124'
foreach ($block in 'checkpoints','gate','paired','ablate') {
    foreach ($split in 'low','high','west','east') {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u guard_franka.py $block --out "$dest/$block/$split" --split $split --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $split" }
    }
    if ($block -eq 'gate') { python -B -m guard_lab.promotion --root $dest --gate --publish }
}
python -B -m guard_lab.score $dest --publish
python -B -m guard_lab.score_rollout $dest --publish
python -B -m guard_lab.score_replay $dest --workers 1 --publish
python -B -m guard_lab.release --root $dest --publish
python -B -m guard_lab.score_report $dest
```

Run `python guard_deploy.py --sim $sim --split low --out runs/selected124` to exercise the published controller selection on one qualification layout. The startup check contributes no independent trials. See the [website export](WEBSITE.md#v124-evidence) for the trial browser.
