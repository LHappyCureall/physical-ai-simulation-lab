# V148 · Closed-loop evaluation on reconstructed contact histories

[Results](REPEAT_RESULTS.md) · [Policy](REPEAT_POLICY.md) · [Rotation model](REPEAT_SPIN.md) · [Recordings](../reference/repeat/) · [Film notes](REPEAT_VIDEO.md)

## Which state is shared?

Each case starts from a fresh Isaac Sim 6.2 world, a new assignment of mass and inertia, a camera observation and an executed probe. At 240 Hz the [runner](../repeat_lab/arm.py) stores the actual nine-axis position targets sent to the drives. For each continuation it reconstructs the physics scene and [reissues the probe](REPEAT_RESET.md). Any change in the joint trace, tool trajectory, object states, contact impulses or final drive readbacks aborts capture. A copied decision image and burst give both policies the same starting observation. All subsequent images come from the new execution. The probe is planned again and its command must match.

These tests use calibrated overhead and oblique RGB-D cameras, a shape scan and colored rigid pieces in a tabletop scene. The simulator provides state labels for training and scoring. The elapsed time for replaying the history is an evaluation cost outside the live planner. A real arm would continue from its own state. Transfer to hardware remains untested.

## Control

The [V144](BRAKE_CONTROL.md) comparator and the new planner share the camera and contact checks. A [lateral model](REPEAT_LATERAL.md) estimates remaining sideways motion from the visible part of the stroke, and a [brake model](REPEAT_EARLY.md) estimates remaining outward drift. Interventions change the rate-limited request. Their logs give separate values for the inherited and additional trim. A visual event can also change the risk cost at the next search.

The [V148 policy](REPEAT_POLICY.md) learns from historical interventions and executed continuations. It uses an offline multi-step objective. No qualification, test or ablation observation changes a learned weight. The [GPU controller](../repeat_lab/budget.py) varies the number of material responses screened and whether to expand the next search layer. The collision and descent vetoes still apply. An [ensemble](REPEAT_SPIN.md) reviews angular risk before issuing the command.

One planning measurement covers the planner, its logged decision, forward kinematics and visual approach decisions, including stops. It excludes rendering, pose registration, per-frame servo updates, motion and simulator restart. All reported planning percentiles pool individual calls. Total perception-to-actuation latency would be higher.

## Panel design

The [fixed schedule](../repeat_lab/robot.py) checks starts against earlier experiments. Four families each supply three qualification, 27 paired and three control layouts. Seeds for the families below increment by one within each panel. Qualification starts at 148052, independent testing at 148062 and controls at 148072. The same two controllers alternate order across pairs, with 54 first executions each. The seven control variants rotate their order.

| Test family | Target, neighbors | Target friction | Lane angle (rad) |
|---|---|---:|---:|
| Low | 105, 9, 4 | 0.272 | 0 |
| High | 107, 4, 54 | 0.449 | 0 |
| West | 104, 11, 2 | 0.337 | −0.10 |
| East | 111, 2, 10 | 0.396 | +0.10 |

The primary population contains new poses and combinations of known shapes. Qualification uses the V144 shape sets. The [freeze record](../reference/repeat/freeze.json) includes all online components and the [release checks](../repeat_lab/criteria.py). We still execute the scheduled panels if a qualification threshold fails.

| Control | Change from full |
|---|---|
| twin | Same controller with a new reconstruction and fresh feedback |
| nolateral | Withhold the V146 correction |
| noearly | Keep only the inherited V141 brake |
| norl | Restore V143 return pricing |
| nobudget | Restore V144 search |
| nospin | Restore V142 orientation predictions |

All panels allow five strokes including the probe. A joint pass requires no more than 10 mm final target distance in XY and no more than 20 mm of radial XY displacement for **each** neighbor relative to its initial center at **every** tick, including retreat, lift and settling. A stop counts as a planner call. Smaller timing percentiles due to early stops should be interpreted with the success rate.

Selection requires a minimum of six qualification successes, matching or beating V144 in qualification, beating it on the primary panel with at least 82 successes, no additional neighbor breaches and planning P95 under 80 ms on both panels. At least 30 complete sequences are required, with the 95% upper confidence bound of mean four-step rotation error below 10°. The reconstructed tapes and 12 independent same-policy physical histories must match. V46 remains the deployment fallback.

## Verify the published evidence

Use the [analysis environment](../CONTRIBUTING.md) and run from the repository root. Replaying the decisions requires CUDA, the native verifier and the published weights. The scoring, rotation and replay commands below verify existing records. A fresh measurement directory needs `--publish` on the first run of each of these six steps, in order. The flag writes local outputs only.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_repeat*.py'
python -B -m repeat_lab.tape_audit
python -B -m repeat_lab.prefix_audit
python -B -m repeat_lab.freeze
$root = 'reference/repeat'
python -B -m repeat_lab.score $root
python -B -m repeat_lab.twins $root
python -B -m repeat_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
python -B -m repeat_lab.replay $root --workers 1
python -B -m repeat_lab.release $root
```

## Collect a new physical panel

Use an unused output directory and keep the frozen model files in the checkout. For a short smoke test run only `smoke` on Low with `--count 1`. Smoke reuses an old layout and cannot enter the published scores.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new148'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate') {
    $extra = @()
    if ($block -eq 'paired') { $extra = @('--studio') }
    foreach ($s in 'low','high','west','east') {
        $dest = "$root/$block/$s"
        & $sim -B -u repeat_franka.py $block --out $dest --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
```
