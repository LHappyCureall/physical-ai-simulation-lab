# V168 · Franka control with repeated action comparisons

[Results](CARRY_RESULTS.md) · [Counterfactuals](CARRY_BRANCHES.md) · [Return learning](CARRY_RETURNS.md) · [Compensation](CARRY_AXES.md) · [Memory](CARRY_SPIN.md) · [Reconstruction](CARRY_VISION.md) · [Films](CARRY_VIDEO.md)

## Decision and feedback

A five-stroke budget includes a probe shared by both controllers. The planner estimates physical properties and screens action sequences on CUDA. V165 prices only unblocked target contacts competing with another target contact at the third decision. An actor, repeated multistep advantage estimate and risk constraints must agree. The original winner cannot receive a surcharge. After the historical East 021 failure we added one more V168 check before any new trial. A predicted safety discount alone cannot buy a change if the sum of the three task-return heads is nonpositive. The V165 diagnostic numbers retain the original rule. Only the new V168 panel is independent of this design choice. An approach refusal can still override the proposal. V166 corrects residual travel on the forward and left axes during contact. V167 retrieves severe turns from earlier experiments, requests extra RGB-D frames and estimates hidden poses. A hidden neighbor can trigger a conservative limit on forward travel. Estimated poses never change the observed visibility flags.

During execution an inherited feedback selector chooses ordinary, damped or guarded joint feedback. A separate scene policy uses retention and six new qualification pairs per family. We added a historical veto after observing the V165 holdout regression and before collecting V168 tests. A retained checkpoint needs nonnegative mean and worst-repeat return gains, no lost net passes and no increase in breaches on the historical holdout to enter deployment. The research panel still runs both arms. Qualification also requires at least four successes, no lost passes and no additional violations against V148, P95 below 80 ms and improvement on passes or violations. A failure while the challenger is selected sends subsequent trials in that scene to V148. The router makes its choice before either arm runs. The 108 paired cases keep both controllers regardless of eligibility. Twelve further layouts run the selected controller alone. Offline self-learning finishes before qualification, and no independent trials can update the weights.

## Evaluation

Joint success requires finishing within 10 mm and keeping each neighbor within 20 mm of reset throughout every push, lift and retreat. Planning time includes proposal generation, costs and approach decisions. Motion, rendering, pose registration and servo feedback are separate. The independent unit is the layout. We count a four-step forecast only when all four post-probe commands physically ran. An offline forecast with a later observation is reported separately.

For every change in the preferred third action that survived approach, repeat both prices twice from the shared two-push prefix. The control substitutes the V148 return charge inside V168. Both arms keep the new feedback and rotation models. The [attribution audit](../carry_lab/impact.py) requires the actual first commands to differ after approach and reports repeated gains and any losses. These conditional replays never augment the 108 primary comparisons.

[Promotion](../carry_lab/criteria.py) requires at least 82 successes, a positive lower bound on the paired improvement, no extra violations, P95 below 80 ms and an upper 95% confidence limit below 10° on at least 30 four-step forecasts. Additional gates check previous learning, all repeated trajectories, qualification, at least three distinct action changes with one repeated win and no loss, and the prospective scene selections. V46 remains the repository fallback unless all gates pass.

## Predeclared scenes

Each block starts at the indicated Low seed, increasing by one for High, West and East. Qualification starts at 168052, independent testing at 168062, controls at 168072 and the single-controller stream at 168082.

| Family | Target, neighbors | Friction | Lane rotation |
|---|---|---:|---:|
| Low | 110, 11, 4 | 0.274 | 0 |
| High | 113, 54, 10 | 0.454 | 0 |
| West | 108, 9, 2 | 0.348 | −0.095 rad |
| East | 112, 4, 54 | 0.402 | +0.095 rad |

All 108 independent pairs use V148 as the established reference and V168 as the challenger. The shapes, friction and lane distribution follow V164 so that both studies cover the same tasks. The starting states, commands and outcomes are new. The paired estimates within each study are the direct comparison.

Twelve other layouts compare eight conditions. They include V164, the learner fitted without repeat executions, no V166 compensation, V148 return pricing, no hidden-pose feedback, V163 angular prediction with its original trigger, V168 and a fresh V168 repeat. The memory ablation changes both rotation and sampling. The hidden-pose ablation keeps the cameras and angular model active.

## Verify from the repository root

Use the [analysis environment](../CONTRIBUTING.md) with a local Isaac Sim installation. These commands compare existing results. The CUDA replay loads the simulator's Python runtime.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reference/carry'
python -B -m unittest discover -s tests -p 'test_carry*.py'
python -B -m carry_lab.interventions
python -B -m carry_lab.returns_fit
python -B -m carry_lab.axes_fit
python -B -m carry_lab.rebuild_fit
python -B -m carry_lab.spin_fit
python -B -m carry_lab.freeze
python -B -m carry_lab.routing $root
python -B -m carry_lab.score $root
python -B -m carry_lab.impact $root
python -B -m carry_lab.route_audit $root
python -B -m carry_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m steady_lab.sensing $root
python -B -m carry_lab.rebuild_fit $root --audit
python -B -m carry_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& $sim -B -u carry_replay.py $root
python -B -m carry_lab.release $root
```

## Collect new runs

```powershell
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new168'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate','deploy') {
    $extra = @()
    if ($block -eq 'paired') {
        python -B -m carry_lab.routing $root --publish
        if ($LASTEXITCODE) { throw 'Qualification failed to run' }
        $extra = @('--studio')
    }
    foreach ($scene in 'low','high','west','east') {
        $dest = "$root/$block/$scene"
        & $sim -B -u carry_franka.py $block --model $model --out $dest --split $scene --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
$changed = @(python -B -m carry_lab.impact $root --schedule)
if ($LASTEXITCODE) { throw 'Cannot read changed cases' }
foreach ($scene in $changed) {
    & $sim -B -u carry_impact.py --renders 6 --model $model --split $scene --out "$root/impact/$scene"
    if ($LASTEXITCODE) { throw 'Replay failed' }
}
```

For fresh runs add `--publish` once to each verification command from scoring through release to write local receipts. Reuse the frozen historical weights and keep new output separate. Fresh rendering, contact outcomes and latency can vary.
