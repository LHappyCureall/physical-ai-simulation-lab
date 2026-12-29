# V136 · Steering after two pushes

[108 pairs](PIVOT_RESULTS.md) · [Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/pivot.html) · [Seven videos](PIVOT_VIDEO.md) · [Recorded experiments](../reference/pivot/)

## Two questions require different experiments

What would happen if Franka changed only the third command? The [branch experiment](PIVOT_BRANCHES.md) restores the same measured state after push two. Three physical executions with fixed starting contacts and different endpoints produce labels. At Low 016, moving the endpoint 4 mm left changed the final miss from 16.54 to 8.12 mm. Across all 24 starts only one of eight failed center executions could be recovered by either intervention. A lucky shift in this one film cannot establish the value of a policy.

Does the new controller help from the beginning of a task? On each **new** layout the robot physically performs one shared probe. Each arm then restores the measured poses, velocities and Franka state. Both arms receive the same post-probe registration. Their second push can differ, so their third pushes generally have different starts. Compare the whole strategies on this panel. Use the earlier fixed-state experiment for the direct effect of a third-push intervention.

## From data to contact

1. [Action learning](PIVOT_POLICY.md) uses three cumulative offline policy updates. The reward combines the pass, neighbor violation, final error, drift and total actions. All branches of one state stay together during fitting. Twenty states contribute gradients. Four were held out of the update and informed the design of the proposal rule. Each supported parent can contribute one lateral alternative on push three. The [action audit](PIVOT_EFFECTS.md) follows proposals through physical review, descent and dispatch.
2. [Search](../pivot_lab/fast.py) retains the earlier GPU shortlist. At three or more remaining pushes, expansion to depth three can end when a feasible two-command trajectory predicts peak drift at or below 18 mm. The controller still checks drift and clearance before moving. The depth limit is a heuristic. It can miss a useful longer route.
3. [Angular risk](PIVOT_SPIN.md) uses the measured visual history and previous impulses to infer three vertical momentum hypotheses. The [planner](../pivot_lab/planner.py) uses the first predicted step of each feasible queue in the descent review. The [offline forecasts](PIVOT_WORLD.md) use the recorded commands to evaluate up to four steps, with separate comparisons for later RGB-D updates. A shorter forecast after a refresh is a different task from four-step open loop.
4. [Feedback](PIVOT_LATERAL.md) uses a fitted response to adjust the V132 servo on target strokes three to five. The extra request is limited to 1.25 mm sideways. Strong braking, missing poses and large neighbor displacement suppress it. A changed request at one tick compares two laws on the same observation and preceding correction. Only a physical rerun measures the full effect on the remaining trajectory.

Both arms inherit the [V132 cameras](FOCUS_CONTROL.md). Registration uses known paint classes, calibrated RGB-D views and an initial shape scan on a tabletop. A second view can recover missing overhead poses during approach and contact. The simulator supplies the initial reset, previous paddle impulses and joint readings. Recorded rigid-body states provide training labels and evaluation. Solver caches are fresh after reset. No evaluation layout updates the frozen model parameters.

## Three disjoint panels

| Panel | Layouts | Physical runs | Controllers | Purpose |
|---|---:|---:|---|---|
| Qualification | 12 | 24 | V132, V136 | New starts with historical shape sets |
| Paired | 108 | 216 | V132, V136 | Independent comparison |
| Ablation | 12 | 60 | Four controls and V136 | Sensitivity to each change |

| Family | Test shape IDs for target, red, green | Target friction | Lane rotation | Paired seed |
|---|---|---:|---:|---:|
| Low | 107, 10, 4 | 0.263 | 0 | 136062 |
| High | 103, 9, 54 | 0.448 | 0 | 136063 |
| West | 104, 2, 11 | 0.329 | −0.095 rad | 136064 |
| East | 105, 4, 9 | 0.407 | +0.095 rad | 136065 |

The [schedule](../pivot_lab/robot.py) checks uniqueness across earlier evaluations. There are 27 paired starts per family. The test uses new combinations of known shapes. Geometry, friction and lane direction change together. V132 always runs first within each pair. Machine load, GPU temperature and execution order can affect timing.

| Control | Single change relative to V136 |
|---|---|
| `noactor` | Omit the signed third-push additions |
| `noservo` | Use V132 steering throughout |
| `nospin` | Return to V131 angular forecasts |
| `nobudget` | Use V132 expansion depth rules |

A joint pass requires target error ≤10 mm at the end and both neighbors within 20 mm of reset over every physics tick at 240 Hz. The five pushes include the probe. Planning P95 covers all calls including stops, candidate generation, physical checks, selection and approach decisions. Camera rendering, registration, servo execution and motion are timed separately or excluded. This is a planning budget, distinct from wall time per robot action.

## Safe selection

The [freeze](../reference/pivot/freeze.json) binds the source, parameters and learning receipts before qualification. The [promotion rule](../pivot_lab/criteria.py) requires retention on the four held-out groups, at least six qualification passes with no loss relative to V132, at least 82 of 108 independent passes and a strict win over V132. Both panels require P95 under 80 ms and no increase in neighbor violations. We interpret stable four-step performance as at least 30 complete windows and a pooled mean error with the upper end of the 95% interval below 10°. [Deployment](../pivot_deploy.py) defaults to V46 if the checks fail or evidence is missing. Qualification failure still permits the preplanned comparison of both experimental policies. See the [decision record](../reference/pivot/promotion.json).

## Verify the published evidence

For a lightweight recount use the [portable instructions](PIVOT_RESULTS.md#recount-the-trials). For full replay use the [repository environment](../CONTRIBUTING.md), PyTorch, the C++17 verifier and CUDA. The original physics run used Isaac Sim 6.2 on Windows. Keep the archived line endings and model files intact for the freeze check. Run the following from the repository root, with the Python environment for analysis active. Change the Sim path to your local installation.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'reference/pivot'
python -B -m unittest discover -s tests -p 'test_pivot*.py'
python -B -m pivot_lab.branches
python -B -m pivot_lab.lateral_control
python -B -m pivot_lab.actor_train
python -B -m pivot_lab.spin_windows
python -B -m pivot_lab.spin_fit
python -B -m pivot_lab.freeze
python -B -m pivot_lab.promotion --gate
python -B -m pivot_lab.score $root
python -B -m pivot_lab.score_replay $root --workers 1
python -B -m pivot_lab.actor_audit $root
python -B -m pivot_lab.spin_rollout $root
python -B -m pivot_lab.spin_audit --root $root
python -B -m pivot_lab.score_report $root
python -B -m pivot_lab.promotion
python -B -m tools.pivot_replay_video $root --verify
```

## Rerun in Isaac Sim

Use a new directory for every run. Run the four families serially on one GPU. Keep the published inputs for the fixed models. To inspect just one paired start add `--count 1` to the simulator command and use `python -B -m pivot_lab.score $dest --block paired --split low --partial`. The complete commands below expect all cases. Kit, GPU timing and contact trajectories can vary across runs.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new136'
if (Test-Path -LiteralPath $dest) { throw 'Choose an unused destination' }
python -B -m pivot_lab.freeze
if ($LASTEXITCODE) { throw 'Frozen inputs differ' }
foreach ($block in 'gate','paired','ablate') {
    $extra = @()
    if ($block -eq 'paired') { $extra = @('--studio') }
    foreach ($family in 'low','high','west','east') {
        $out = "$dest/$block/$family"
        & $sim -B -u pivot_franka.py $block --out $out --split $family --model $model --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$out/complete.txt" -Raw).Trim() -ne 'OK') { throw "Check $out" }
    }
    if ($block -eq 'gate') {
        python -B -m pivot_lab.promotion --root $dest --gate --publish
        if ($LASTEXITCODE) { throw 'Incomplete qualification' }
    }
}
python -B -m pivot_lab.score $dest --publish
python -B -m pivot_lab.score_replay $dest --workers 1 --publish
python -B -m pivot_lab.actor_audit $dest --publish
python -B -m pivot_lab.spin_rollout $dest --publish
python -B -m pivot_lab.spin_audit --root $dest --publish
python -B -m pivot_lab.score_report $dest
```

To check the published default on one qualification layout, run `python -B pivot_deploy.py --sim $sim --split low --out runs/selected136` with a fresh output directory. That run is excluded from the 108 pairs.
