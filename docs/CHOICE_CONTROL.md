# V160 · Learning to choose the third contact

[Results](CHOICE_RESULTS.md) · [Replay data](CHOICE_BRANCHES.md) · [Return learning](CHOICE_RETURNS.md) · [Rotation](CHOICE_SPIN.md) · [Films](CHOICE_VIDEO.md)

## Scope

The V156 learner changed 41 second-push costs and zero third-push costs in its independent evaluation. Its first choice never changed. V160 uses the third push to test the entire path from an offline policy update through to a different physical command. Four kinds of evidence have different roles.

1. [V157 interventions](../reference/choice/branches/audit.json) supply paired returns. History through push two comes from previously evaluated V156 layouts. A changed assignment after an approach veto is ineligible. Camera repeats stay with their original layout. V158 trains the actor on target contacts and retains a separate calibration and behavioral holdout partition.
2. The [freeze](../reference/choice/freeze.json) covers model weights, training receipts, source digests and layout identities. Six new qualification pairs per family determine provisional use. The controller cannot update weights on any of these new tests.
3. The 108 independent layouts have both a V148 execution and a V160 execution in rotating order. Each starts from an identical realized probe. Both remain in the primary score regardless of the provisional decision. A separate stream of 12 layouts runs just one selected policy. A further 12 layouts compare eight controllers.
4. [Action replays](../choice_lab/impact.py) test whether a changed proposal results in a different command. We repeat only the cases in which the learned score changed the first choice at push three and that choice survived the original descent. These runs never add extra successes to the primary evaluation.

## Planning and feedback

On each step the [planner](../choice_lab/planner.py) screens commands in parallel on CUDA and applies the inherited geometry, tipping and neighbor checks. The V159 model supplies the angular forecast. The V158 actor scores target options only at push three, providing a bounded adjustment to the V148 continuation value. An unsupported state or a small advantage relative to estimated uncertainty leaves the value unchanged. An approach refusal can override the first proposal. We log the original command pool, each score, the initial choice and the last accepted index separately.

At every feedback sample, Franka applies a V154 recursive RGB-D filter and chooses the strength of an optional two-axis correction. All three modes keep the underlying V148 controller and its independent braking checks.

| Mode | Condition, in priority order | Action |
|---|---|---|
| Guard | A previous brake, missing body, peak drift at least 10 mm, exposure at least 0.8, uncertainty above 0.65 mm or severe-turn probability at least 0.35 | Disable the extra two-axis request |
| Damped | Reversal probability above 0.40, severe-turn probability at least 0.15, exposure at least 0.35 or uncertainty above 0.25 mm | Apply 40% of the uncertainty-scaled request |
| Joint | Otherwise | Apply the normal uncertainty-scaled request |

The exposure combines observed drift and the previous sensor report. The drift and brake history at the policy switch comes from earlier samples. The underlying controller also checks the current frame before it issues any extra request. Tracking still requires calibrated RGB-D, segmentation and known object geometry. The held-out units are layouts in the simulator.

## Attribution and risk limits

For the same valid shortlist, subtract the online return charge and restore the V148 charge. This identifies a change in the preferred plan while retaining all other terms. The physical check reconstructs the two-push prefix twice, then runs V160 and its no-credit control with fresh camera streams. Both initial proposals must reproduce the score calculation. A replacement or a change only to later commands does not count as a distinct issued action. Differences between newly rendered observations remain a source of noise.

The [router](../choice_lab/routing.py) uses the V158 retention result and six qualification pairs per family. A provisional V160 policy needs at least four passes, no lost V148 pass or additional breach, planning P95 under 80 ms and either more passes or fewer breaches. Only the selected arm's terminal result can trigger fallback. After a failed V160 trial the following case and all remaining cases in that scene use V148. No failure is removed. The single-controller stream restarts from the same qualification receipt. The task monitor uses terminal simulator measurements.

[Permanent adoption](../choice_lab/criteria.py) requires verified physical histories for all 71 starts and exclusion of any replaced intervention from learning, agreement on all 12 fresh closed-loop physical repeats, accepted retention, and more gained than lost passes among at least three distinct replayed changes. The candidate must pass at least 12 qualification layouts and match or beat the reference there. It needs at least 82 primary passes, more than V148. Neither block may increase breaches or exceed the planning budget. The 95% upper confidence limit on mean four-step SO(3) error must be below 10° over at least 30 complete sequences. Each family must qualify, remain selected in both streams, meet the latency limit and match or beat the reference on local passes and breaches. V46 remains the permanent fallback. This simulation study does not authorize hardware control.

## Exploratory direct selection

After qualification produced no changes of the first choice, we added a separate test of the binary V158 actor. Its [own protocol](../choice_lab/direct.py) was fixed while the primary Low scene was running, before scoring the primary panel. The supplementary script first identifies the winner with the learned fee removed and the most separated eligible option for the same target body. It compares these two commands using the actor and its calibrated margin. If it prefers the alternative, both choices are physically re-executed from the same two-push history. This changes only how push three is chosen. Both arms retain the approach veto and use the no-credit controller thereafter.

The direct-selection script initially omitted the unit scalar in the three calibration quaternions. PhysX rejected those initial scan poses. The affected preliminary captures were discarded. The [correction record](../reference/choice/supplement-correction.json) identifies the single initialization change. We reran the entire supplement with the corrected poses. Selection, scoring, training and the primary experiment were unchanged.

These conditional replays use primary layouts a second time. The two replay sets can overlap and never count as new independent test cases. Their results cannot change qualification or promotion.

### Targeted repeatability check

We repeated every case where the direct policy and the no-update arm disagreed on the pass flag. Each received three more paired realizations with fresh images from the fork onward, alternating the first controller relative to the previous realization. Each arm went first twice over the four realizations. The [audit](../choice_lab/confirm.py) recomputes physical histories, checks the actual contact and scores every trial. This is an outcome-selected diagnostic. No additional run contributes to the success rate.

## Predeclared scenes

Each block starts at the indicated Low seed, increasing by one for High, West and East. Qualification starts at 160052, independent testing at 160062, controls at 160072 and the single-controller stream at 160082.

| Family | Target, neighbors | Friction | Lane rotation |
|---|---|---:|---:|
| Low | 105, 11, 4 | 0.273 | 0 |
| High | 107, 54, 10 | 0.452 | 0 |
| West | 111, 9, 2 | 0.349 | −0.095 rad |
| East | 104, 4, 54 | 0.401 | +0.095 rad |

The eight controls are V156, fixed confidence margin, no dynamic servo switching, no learned return adjustment, zero margin with support and physical checks intact, V155 rotation, full V160 and a repeated full V160 execution.

## Verify from the repository root

Use the [analysis environment](../CONTRIBUTING.md) with a local Isaac Sim installation. These commands compare existing results. The CUDA replay loads the simulator's Python runtime.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reference/choice'
python -B -m unittest discover -s tests -p 'test_choice*.py'
python -B -m choice_lab.interventions
python -B -m choice_lab.returns_fit
python -B -m choice_lab.freeze
python -B -m choice_lab.routing $root
python -B -m choice_lab.score $root
python -B -m choice_lab.impact $root
python -B -m choice_lab.direct $root
python -B -m choice_lab.confirm $root
python -B -m choice_lab.route_audit $root
python -B -m choice_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m steady_lab.sensing $root
python -B -m choice_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& $sim -B -u choice_replay.py $root
python -B -m choice_lab.release $root
```

## Collect new runs

```powershell
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new160'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate','deploy') {
    $extra = @()
    if ($block -eq 'paired') {
        python -B -m choice_lab.routing $root --publish
        if ($LASTEXITCODE) { throw 'Qualification failed to run' }
        $extra = @('--studio')
    }
    foreach ($scene in 'low','high','west','east') {
        $dest = "$root/$block/$scene"
        & $sim -B -u choice_franka.py $block --model $model --out $dest --split $scene --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
$changed = @(python -B -m choice_lab.impact $root --schedule)
if ($LASTEXITCODE) { throw 'Cannot read changed cases' }
foreach ($scene in $changed) {
    & $sim -B -u choice_impact.py --model $model --split $scene --out "$root/impact/$scene"
    if ($LASTEXITCODE) { throw 'Replay failed' }
}
$direct = @(python -B -m choice_lab.direct $root --schedule)
if ($LASTEXITCODE) { throw 'Cannot read direct choices' }
foreach ($scene in $direct) {
    & $sim -B -u choice_direct.py --model $model --split $scene --out "$root/direct/$scene"
    if ($LASTEXITCODE) { throw 'Direct test failed' }
}
```

For the new capture, append `--publish` once to each verification command from `choice_lab.score` through `choice_lab.release` to generate its local receipts. After generating `scores/direct.json` and before running `choice_lab.confirm`, collect the targeted repeats. Rendering and timing can vary between fresh runs.

```powershell
$rows = (Get-Content "$root/scores/direct.json" -Raw | ConvertFrom-Json).rows
$scenes = $rows | Where-Object { $_.full.success -ne $_.norl.success } | Select-Object -ExpandProperty split -Unique
foreach ($scene in $scenes) {
    & $sim -B -u choice_confirm.py --model $model --split $scene --out "$root/confirm/$scene"
    if ($LASTEXITCODE) { throw 'Confirmation failed' }
}
```
