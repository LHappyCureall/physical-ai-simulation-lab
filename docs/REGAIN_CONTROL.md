# V176 · Can Franka recover a missed push?

[Results](REGAIN_RESULTS.md) · [Remaining distance](REGAIN_RUNOUT.md) · [Lateral control](REGAIN_SIDE.md) · [Rotation](REGAIN_SPIN.md) · [Policy](REGAIN_RETURNS.md) · [Films](REGAIN_VIDEO.md)

## From a visual brake to a new action

The controller estimates the remaining goal offset after a brake and checks the estimate against a new settled observation. A follow-up uses one of the original five pushes. The contact generator tests short target-first strokes and a lateral model considers steering both left and right. Each module contributes at most two new proposals to the CUDA screen. The solver checks finalists under material variation. A visual approach veto can still cancel the motion. Each new proposal retains a separate record of generation, screening and execution.

For each feasible queue the V175 model predicts the angular correction along the queue. The planner uses the corrected path to estimate the swept edge near other objects. The edge term, including the confidence adjustment and tail probability, has a magnitude limit equivalent to 1 mm of cost. It is separate from the existing hard collision checks. The learned returns can change the rank of target contacts only after a support, uncertainty, risk and progress check. History supplies matched third-push interventions and observational examples at the other three stages. All training precedes the independent trials.

Training uses repeated historical interventions and rehearsal. It proceeds in batches with a checkpoint retention test after each batch. The deployed router and the research challenger are separate. Before a scene qualifies, the historical checkpoint needs an active calibration decision, no net loss of holdout passes, no extra breaches, a nonnegative mean return change and a nonnegative average change on the worse repetition. Scene qualification also requires at least four passes in six layouts, no losses or additional breaches, improvement on passes or violations, and P95 below 80 ms. A failure of a provisionally selected challenger returns subsequent choices to V148. The router chooses before any controller runs and receives only the selected outcome. Independent test outcomes never update weights.

## Scoring and promotion

One layout is one statistical unit. The action budget includes the probe and up to four later pushes. Each controller starts from the same measured probe and gets fresh images thereafter. Joint success requires a final goal distance of at most 10 mm and neighbor displacement of at most 20 mm through every physics step including withdrawal and lift. Planning time includes all proposal, ranking and approach decisions. Pose registration, rendering, servo updates and physical execution are separate. The four-step endpoint uses only complete post-probe sequences with no later observations. Single-restart diagnostics have a shorter open-loop interval.

[Promotion](../regain_lab/criteria.py) requires at least 82/108 successes, positive lower confidence bounds for gains over both references, no increase in breaches, pooled planning P95 below 80 ms and a four-step mean error with upper 95% limit below 10° on at least 30 endpoints. It also checks qualification, exact prefixes, retention, twin trajectories, repeated substitutions and prospective scene routing. At least three distinct starts must exhibit changed commands, with one repeated win and no losses. V46 remains the repository fallback unless all gates pass.

## Predeclared scenes

Each block starts at the indicated Low seed, increasing by one for High, West and East. Qualification starts at 176052, independent testing at 176062, controls at 176072 and the single-controller stream at 176082.

| Family | Target, neighbors | Friction | Lane rotation |
|---|---|---:|---:|
| Low | 110, 11, 4 | 0.274 | 0 |
| High | 113, 54, 10 | 0.454 | 0 |
| West | 108, 9, 2 | 0.348 | −0.095 rad |
| East | 112, 4, 54 | 0.402 | +0.095 rad |

The [frozen manifest](../reference/regain/freeze.json) binds the code, weights, training evidence and seeds before qualification. The 108-layout primary panel compares V148, V172 and V176 with the same measured probe. Each controller goes first nine times per scene. A separate ablation panel runs eight variants on each of 12 layouts.

| Label | Intervention |
|---|---|
| v172 | Previous controller |
| norepeat | Train the action values using the first execution of each branch |
| norunout | Keep the brake and its forecast, suppress the short follow-up proposals |
| norl | Restore V148 return pricing on pushes two through five |
| noside | Remove new lateral proposals and the lateral surcharge |
| nospin | Use V171 for the queued forecasts and the visual trigger |
| full | V176 challenger |
| twin | Repeat V176 after a new reset |

Twelve more layouts run only the selected controller. Together with 24 qualification pairs the four blocks comprise 480 physical executions. If the learned return changes the preferred third command and that command survives approach, we repeat both prices twice from the same history. The control restores V148 pricing at this decision alone. This conditional attribution test is separate from the primary panel. A difference in a replayed ranking does not establish an improvement in actual execution.

## Verify from the repository root

Use the [analysis environment](../CONTRIBUTING.md) with a local Isaac Sim installation. These commands compare existing results. The CUDA replay loads the simulator's Python runtime.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reference/regain'
python -B -m unittest discover -s tests -p 'test_regain*.py'
python -B -m regain_lab.runout_fit
python -B -m regain_lab.topup_replay
python -B -m regain_lab.interventions
python -B -m regain_lab.side_fit
python -B -m regain_lab.side_fit --audit
python -B -m regain_lab.spin_fit
python -B -m regain_lab.returns_fit
python -B -m regain_lab.freeze
python -B -m regain_lab.routing $root
python -B -m regain_lab.score $root
python -B -m regain_lab.impact $root
python -B -m regain_lab.route_audit $root
python -B -m regain_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m steady_lab.sensing $root
python -B -m carry_lab.rebuild_fit $root --audit
python -B -m pulse_lab.stop_fit $root --audit
python -B -m regain_lab.runout_fit $root --audit
python -B -m regain_lab.effects $root
python -B -m regain_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& $sim -B -u regain_replay.py $root
python -B -m regain_lab.release $root
```

## Collect new runs

```powershell
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new176'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate','deploy') {
    $extra = @()
    if ($block -eq 'paired') {
        python -B -m regain_lab.routing $root --publish
        if ($LASTEXITCODE) { throw 'Qualification failed to run' }
        $extra = @('--studio')
    }
    foreach ($scene in 'low','high','west','east') {
        $dest = "$root/$block/$scene"
        & $sim -B -u regain_franka.py $block --model $model --out $dest --split $scene --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
$changed = @(python -B -m regain_lab.impact $root --schedule)
if ($LASTEXITCODE) { throw 'Cannot read changed cases' }
foreach ($scene in $changed) {
    & $sim -B -u regain_impact.py --renders 6 --model $model --split $scene --out "$root/impact/$scene"
    if ($LASTEXITCODE) { throw 'Replay failed' }
}
```

For fresh runs add `--publish` once to each verification command from scoring through release to write local receipts. Reuse the frozen historical weights and keep new output separate. Fresh rendering, contact outcomes and latency can vary.
