# V117–V120 · What can the arm still do after push four?

[Compare trajectories](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#trials) · [Results](FINALE_RESULTS.md) · [Terminal learning](FINALE_VALUE.md) · [Angular model](FINALE_WORLD.md) · [Films](FINALE_VIDEO.md)

The arm has five moves, including the probe. [V116](RESERVE_RESULTS.md) hit its immediate progress quota on ten of eleven early interventions. Only four finished successfully. In V120, a fourth push competes with other moves based on the placement it can still achieve after one more contact.

## V117 · Look ahead through the fifth contact

For each fourth-push search the [planner](../finale_lab/planner.py) evaluates single strokes and expands up to five distinct parents. It generates up to four possible fifth contacts for each from the predicted endpoint. Candidate directions range from a goal-centered push to a 35° turn. The GPU screens the initial pool. A nominal rigid-body rollout propagates each parent, and an implicit solver checks shortlisted queues against five material hypotheses.

The remaining-budget head sees the estimated friction, object poses from RGB-D, proposed stroke and predicted first endpoint. It estimates joint success, discounted return and expected distance beyond the 10 mm goal disk. The [utility function](../finale_lab/value.py) combines all three outputs. It influences which parents reach physical review and contributes up to ±6 mm of equivalent cost to the final ranking. A forecast of high return cannot admit a queue over the displacement limit.

For a selected pair, the planner sends only the first command. It evaluates the second again after fresh observations and can change or cancel it. The [interactive view](https://lhappycureall.github.io/physical-ai-simulation-lab/finale.html#trials) shows the two proposed tool paths alongside the new decision. A rejected search still has access to the single short retry, with the same displacement constraint.

## V118 · Compare two actions at a common start

We selected all 34 V116 training layouts with at least two feasible fourth commands separated by 2 mm or more in a start or end coordinate. The original selection competes with the lowest-cost qualifying alternative. The choice of alternative precedes the new outcome. The [training audit](../reference/finale/branches/audit.json) measures all three objects’ largest pairwise position and quaternion-angle discrepancies between the two new launches and the source launch.

1. **Repeat the full trial.** [Execute](../finale_lab/branches.py) the three stored commands after two independent resets, with fresh RGB-D feedback. Each arm then takes its assigned fourth action. Seven of 34 pairs stayed within 2 mm and 5° at the branch point.
2. **Restore the recorded object state.** [Start a new trial](../finale_lab/checkpoint.py) at each recorded third endpoint. Set each body’s transform, linear velocity and angular velocity before the first physics tick. Franka starts in park. Contact caches and image buffers are fresh. [The audit](../reference/finale/checkpoints/audit.json) checks every restored pose and velocity. It requires position and rotation error below or equal to 0.01 mm and 0.01°, and absolute velocity-component error no greater than 0.00001 in SI units.
3. **Execute and measure.** For both reset methods the original observation and material estimate define the recorded fourth-push pool. The arm receives a new camera stream and runs V116 again for push five when needed. Suffix files store only those new contacts. For learning, the original physical prefix supplies the earlier reward and peak displacement. A prior breach still invalidates the outcome.

Training takes each layout once, preferring a matched full trial, then a verified restored pair. The restored starts are a controlled comparison of two commands at a measured body state. Restoring the object tensors does not reproduce prior solver memory. The 136 training executions are separate from qualification and independent evaluation.

## V119 · Rotation, angular momentum and tilt

The [angular model](FINALE_WORLD.md) predicts the three bodies’ rotational angular momenta and an orbital component at nine times around the target’s peak angular speed. It combines them with the earlier signed hypotheses, observed poses and hand impulses. The controller ranks verified queues with angular uncertainty and requests faster feedback on risky contacts. One ablation restores the V115 predictor.

A separate [inclination model](../finale_lab/tip.py) uses measured poses, the first command, inferred friction and the verified nominal endpoint. Its three cumulative logits predict whether each body will reach 5°, 15° or 45° relative to the table normal at any time during the stroke. We enforce monotonicity and take the largest weighted severity across bodies. The weights are 0.35, 0.65 and 3.0, respectively. A linear ramp from 0.0065 to 0.0125 maps severity into a bounded warning score. The planner adds up to 8 mm of cost and requests 30 Hz RGB-D when this score reaches 0.15.

The score is a prioritization rule. Only four body-strokes in the 2,362-stroke fit set reached 45°, and only three in the 540-stroke historical holdout. The [training record](../reference/finale/tip.json) reports event counts and Brier scores. With this imbalance, small Brier scores alone cannot establish useful discrimination. We inspected historical score ranges while setting the warning ramp. The new scenes supply the independent check.

## V120 · Real-time risk constraints

The controller retains V116’s 20 mm peak limit for both neighbors through lift, with a 15 or 30 Hz camera policy after the probe. The scorer reconstructs horizontal displacement from reset at every 240 Hz tick, including approach, descent, release, park and settling. A pass additionally requires at most 10 mm of final target error. Tilt at or above 45° is a separate diagnostic on all three bodies. A pass under the horizontal rule can still involve tipping.

The two arms share a 12-worker CPU budget on the test machine. [V120 dispatch](../finale_lab/dispatch.cpp) lets workers claim nominal branches and material lanes from a shared counter. The same C++ Newton–Krylov solver integrates each trajectory sequentially. Each lane owns its states and counters. Tests compare orientations, peak drift and solver statistics against the original execution path. V116 uses the original dispatch with the same number of workers. Timings include ranking, recovery and GPU synchronization. They exclude sensing, servo updates, physical movement and startup.

## Independent tests

The [schedule](../finale_lab/robot.py) checks reset uniqueness through V116. Each layout gets a V116 run followed by V120, with independent observations. The shapes are familiar. The new combinations test transfer across scene configuration, material and approach direction.

| Family | Target, red, green IDs | Friction | Added lane angle (rad) |
|---|---|---:|---:|
| Low | 105, 4, 10 | 0.246 | 0 |
| High | 103, 2, 54 | 0.449 | 0 |
| West | 107, 9, 4 | 0.332 | −0.14 |
| East | 100, 11, 2 | 0.401 | +0.14 |

The panel contains 27 pairs per family. Separate sets cover 12 qualification pairs and 12 starts with five physical policies. `noreturn` removes the new terminal model and paired search extension. `notip` removes the tilt penalty and its camera trigger. `nospin` uses V115 angular forecasts. `fixed` uses a base shortlist of 40, with the inherited feasibility reserve. `full` uses all V120 components.

We [freeze](../reference/finale/freeze.json) training results, checkpoints and control code before qualification. The [promotion rule](../finale_lab/criteria.py) requires at least six qualification passes, no fewer than V116, at least 82 primary passes and more than V116. Neither panel may incur more breaches or reach 80 ms planning P95. All three learning updates must pass retention. The four-step SO(3) error needs at least 30 complete sequences and a 95% upper confidence bound below 10°. A failed check leaves V46 as default.

## Reproduction

Use the project [setup](../CONTRIBUTING.md) and the repository root. Start with the [portable review](../examples/v120-review.zip) for outcome checks. To replay published sensor data, use a CUDA environment with the native verifier on PATH. The original run used local Isaac Sim 6.2.0-rc.14 and an RTX 4090. Planning time includes screen synchronization and retries. Image capture, registration, warmup and arm motion are measured separately or excluded.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/finale'
python -B -m unittest discover -s tests -p 'test_finale*.py'
python -B -m finale_lab.branch_audit
python -B -m finale_lab.checkpoint
python -B -m finale_lab.value_train
python -B -m finale_lab.tip_train
python -B -m finale_lab.spin_windows
python -B -m finale_lab.spin_fit
python -B -m finale_lab.score $root
python -B -m finale_lab.score_rollout $root
python -B -m finale_lab.score_replay $root --workers 1
python -B -m finale_lab.value_audit
python -B -m finale_lab.release
python -B -m finale_lab.spin_audit
python -B -m finale_lab.freeze
python -B -m finale_lab.promotion
```

For **new physical executions** choose an empty output directory and set the path to your Isaac Sim launcher. The following uses the published weights. Keep published reference files in place. Scoring a new panel need not reproduce every physical tick or timing.

```powershell
$sim = 'C:/omninverse/python.bat'
$dest = 'runs/new120'
$model = 'reference/rescue/learning/weights.npz'
foreach ($block in 'gate','paired','ablate') {
    foreach ($split in 'low','high','west','east') {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u finale_franka.py $block --out "$dest/$block/$split" --split $split --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $split" }
    }
    if ($block -eq 'gate') { python -B -m finale_lab.promotion --root $dest --gate --publish }
}
python -B -m finale_lab.score $dest --publish
python -B -m finale_lab.score_replay $dest --workers 1 --publish
python -B -m finale_lab.score_rollout $dest --publish
python -B -m finale_lab.release --root $dest --publish
python -B -m finale_lab.score_report $dest
```

For an isolated check of the published default, run `python finale_deploy.py --sim $sim --split low --out runs/selected120`. This single qualification start is excluded from the results. See [film production](FINALE_VIDEO.md) and [website export](WEBSITE.md#v120-evidence).

To repeat the training interventions, use an empty folder separate from the evaluation panel. The recorded V116 prefix is the common source.

```powershell
foreach ($block in 'branches','checkpoints') {
    foreach ($split in 'low','high','west','east') {
        & $sim -B -u finale_franka.py $block --out "runs/training120/$block/$split" --split $split --model $model --renders 6
        if ($LASTEXITCODE) { throw "Branch capture failed for $block $split" }
    }
}
```
