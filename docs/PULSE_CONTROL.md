# V172 · How to compare three closed-loop Franka controllers

[Results](PULSE_RESULTS.md) · [Braking](PULSE_STOP.md) · [Image timing](PULSE_CLOCK.md) · [Rotation](PULSE_SPIN.md) · [Branch protocol](PULSE_BRANCHES.md) · [Value learning](PULSE_RETURNS.md) · [Films](PULSE_VIDEO.md)

## From history to a frozen controller

After each accepted probe, V172 generates candidate pushes on CUDA and checks the arm’s approach. At push three the conservative policy can change the ranking of feasible target contacts. A candidate must have support from repeated interventions, the actor and the risk model. A discount for lower inferred risk cannot compensate for a nonpositive sum of predicted task returns. New observations can stop a descent. During execution a visual drift estimate can limit the forward speed of the whole command, including its nominal motion. A latched brake remains active through lift. We record its actual Cartesian setpoints and reconstruct them in the audit.

Training uses repeated historical interventions and rehearsal. It proceeds in batches with a checkpoint retention test after each batch. The deployed router and the research challenger are separate. Before a scene qualifies, the historical checkpoint needs an active calibration decision, no net loss of holdout passes, no extra breaches, a nonnegative mean return change and a nonnegative average change on the worse repetition. Scene qualification also requires at least four passes in six layouts, no losses or additional breaches, improvement on passes or violations, and P95 below 80 ms. A failure of a provisionally selected challenger returns subsequent choices to V148. The router chooses before any controller runs and receives only the selected outcome. Independent test outcomes never update weights.

## Scoring and promotion

One layout is one statistical unit. The action budget includes the probe and up to four later pushes. Each controller starts from the same measured probe and gets fresh images thereafter. Joint success requires a final goal distance of at most 10 mm and neighbor displacement of at most 20 mm through every physics step including withdrawal and lift. Planning time includes all proposal, ranking and approach decisions. Pose registration, rendering, servo updates and physical execution are separate. The four-step endpoint uses only complete post-probe sequences with no later observations. Single-restart diagnostics have a shorter open-loop interval.

[Promotion](../pulse_lab/criteria.py) requires at least 82/108 successes, positive lower confidence bounds for gains over both references, no increase in breaches, pooled planning P95 below 80 ms and a four-step mean error with upper 95% limit below 10° on at least 30 endpoints. It also checks qualification, exact prefixes, retention, twin trajectories, repeated substitutions and prospective scene routing. At least three distinct starts must exhibit changed commands, with one repeated win and no losses. V46 remains the repository fallback unless all gates pass.

## Predeclared scenes

Each block starts at the indicated Low seed, increasing by one for High, West and East. Qualification starts at 172052, independent testing at 172062, controls at 172072 and the single-controller stream at 172082.

| Family | Target, neighbors | Friction | Lane rotation |
|---|---|---:|---:|
| Low | 110, 11, 4 | 0.274 | 0 |
| High | 113, 54, 10 | 0.454 | 0 |
| West | 108, 9, 2 | 0.348 | −0.095 rad |
| East | 112, 4, 54 | 0.402 | +0.095 rad |

The [frozen manifest](../reference/pulse/freeze.json) precedes qualification. The primary panel compares V148, V168 and V172 on 108 layouts. All three see the same starting probe within each layout. First position rotates equally between the three controllers within each scene. A separate 12-layout ablation panel runs V168, a single-execution learner, no speed cap, V148 pricing, midpoint camera timing, V167 prediction and trigger, V172 and a fresh V172 repeat. The clock ablation keeps the original number of frames per trigger. The rotation ablation changes both forecasting and the trigger. Twelve more layouts exercise only the selected controller. With 24 qualification pairs the total is 480 executions.

Whenever the learned price changes the preferred third command and it survives approach, we run both prices twice from the same two-push prefix. The control restores the V148 price within V172. These conditional replays and the historical interventions are excluded from the primary panel.

## Verify from the repository root

Use the [analysis environment](../CONTRIBUTING.md) with a local Isaac Sim installation. These commands compare existing results. The CUDA replay loads the simulator's Python runtime.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reference/pulse'
python -B -m unittest discover -s tests -p 'test_pulse*.py'
python -B -m pulse_lab.interventions
python -B -m pulse_lab.returns_fit
python -B -m pulse_lab.stop_fit
python -B -m pulse_lab.isolate
python -B -m pulse_lab.clock_fit
python -B -m pulse_lab.clock_pair
python -B -m pulse_lab.spin_repeat
python -B -m pulse_lab.spin_fit
python -B -m pulse_lab.freeze
python -B -m pulse_lab.routing $root
python -B -m pulse_lab.score $root
python -B -m pulse_lab.impact $root
python -B -m pulse_lab.route_audit $root
python -B -m pulse_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m steady_lab.sensing $root
python -B -m carry_lab.rebuild_fit $root --audit
python -B -m pulse_lab.stop_fit $root --audit
python -B -m pulse_lab.effects $root
python -B -m pulse_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& $sim -B -u pulse_replay.py $root
python -B -m pulse_lab.release $root
```

## Collect new runs

```powershell
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new172'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate','deploy') {
    $extra = @()
    if ($block -eq 'paired') {
        python -B -m pulse_lab.routing $root --publish
        if ($LASTEXITCODE) { throw 'Qualification failed to run' }
        $extra = @('--studio')
    }
    foreach ($scene in 'low','high','west','east') {
        $dest = "$root/$block/$scene"
        & $sim -B -u pulse_franka.py $block --model $model --out $dest --split $scene --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
$changed = @(python -B -m pulse_lab.impact $root --schedule)
if ($LASTEXITCODE) { throw 'Cannot read changed cases' }
foreach ($scene in $changed) {
    & $sim -B -u pulse_impact.py --renders 6 --model $model --split $scene --out "$root/impact/$scene"
    if ($LASTEXITCODE) { throw 'Replay failed' }
}
```

For fresh runs add `--publish` once to each verification command from scoring through release to write local receipts. Reuse the frozen historical weights and keep new output separate. Fresh rendering, contact outcomes and latency can vary.
