# V152 · Can matched contact histories improve the next push?

[Results](BELIEF_RESULTS.md) · [Policy](BELIEF_POLICY.md) · [Recordings](../reference/belief/) · [Film notes](BELIEF_VIDEO.md)

## Which state is shared?

Each case starts from a fresh Isaac Sim 6.2 world, a new assignment of mass and inertia, a camera observation and an executed probe. At 240 Hz the [runner](../belief_lab/arm.py) stores the actual nine-axis position targets sent to the drives. For each continuation it reconstructs the physics scene and [reissues the probe](REPEAT_RESET.md). Any change in the joint trace, tool trajectory, object states, contact impulses or final drive readbacks aborts capture. A copied decision image and burst give both policies the same starting observation. All subsequent images come from the new execution. The probe is planned again and its command must match.

These tests use calibrated overhead and oblique RGB-D cameras, a shape scan and colored rigid pieces in a tabletop scene. The simulator provides state labels for training and scoring. The elapsed time for replaying the history is an evaluation cost outside the live planner. A real arm would continue from its own state. Transfer to hardware remains untested.

## Control

The [V148 comparator](REPEAT_CONTROL.md) runs its published controller on the new initial conditions. V152 adds a [recursive RGB-D estimator](BELIEF_VISION.md) to the feedback loop, [three angular momentum hypotheses](BELIEF_SPIN.md) to the shortlist evaluation and a [joint travel and steering correction](BELIEF_JOINT.md) late in each target stroke. The legacy brake takes priority. The new controller keeps the five-stroke limit and the V148 GPU screen.

[Physical branch learning](BELIEF_POLICY.md) changes the value of candidate commands after the probe. The additional risk fee uses predicted drift, breach probability, angular disagreement, current neighbor displacement and the most recent visual uncertainty. All models stay frozen throughout qualification, independent tests and ablations. The online planner reviews the first contact of each shortlisted sequence. Four-step rotation accuracy is measured separately on the sequence of commands that was actually executed. No future camera update is visible to the open-loop forecaster.

One planning measurement covers the planner, its logged decision, forward kinematics and visual approach decisions, including stops. It excludes rendering, pose registration, per-frame servo updates, motion and simulator restart. All reported planning percentiles pool individual calls. Total perception-to-actuation latency would be higher.

## Panel design

The [fixed schedule](../belief_lab/robot.py) checks starts against earlier experiments. Four families each supply three qualification, 27 paired and three control layouts. Seeds for the families below increment by one within each panel. Qualification starts at 152052, independent testing at 152062 and controls at 152072. The same two controllers alternate order across pairs, with 54 first executions each. The seven control variants rotate their order.

| Test family | Target, neighbors | Target friction | Lane angle (rad) |
|---|---|---:|---:|
| Low | 104, 2, 9 | 0.267 | 0 |
| High | 105, 54, 4 | 0.452 | 0 |
| West | 107, 10, 11 | 0.340 | −0.10 |
| East | 111, 4, 2 | 0.391 | +0.10 |

The primary population contains new poses and combinations of known shapes. Qualification uses the V148 shape sets. The [freeze record](../reference/belief/freeze.json) includes all online components and the [release checks](../belief_lab/criteria.py). We still execute the scheduled panels if a qualification threshold fails.

| Control | Change from full |
|---|---|
| twin | Same controller with a new reconstruction and fresh feedback |
| nofilter | Feed raw pose rows to the servo and the descent check. Omit uncertainty and missing counts from the additional risk fee |
| nojoint | Disable the V151 endpoint change while retaining inherited steering and braking |
| norl | Restore the V148 continuation value while keeping V152 risk pricing |
| norisk | Remove only the extra adaptive fee. Preserve all inherited safety checks |
| nospin | Restore V148 forecasts. Their outputs do not include the new momentum spread |

All panels allow five strokes including the probe. A joint pass requires no more than 10 mm final target distance in XY and no more than 20 mm of radial XY displacement for **each** neighbor relative to its initial center at **every** tick, including retreat, lift and settling. A stop counts as a planner call. Smaller timing percentiles due to early stops should be interpreted with the success rate.

Selection requires a minimum of six qualification successes, matching or beating V148 in qualification, beating it on the primary panel with at least 82 successes, no additional neighbor breaches and planning P95 under 80 ms on both panels. At least 30 complete sequences are required, with the 95% upper confidence bound of mean four-step rotation error below 10°. All 24 training pairs must have verified probe histories and distinct executed alternatives. All 12 same-policy continuations must match their twins on the recorded physical trajectories. V46 remains the deployment fallback.

## Verify the published evidence

Use the [analysis environment](../CONTRIBUTING.md) and run from the repository root. Replaying the decisions requires CUDA, the native verifier and the published weights. The scoring, rotation and replay commands below verify existing records. A fresh measurement directory needs `--publish` on the first run of each of the eight evaluation steps after assigning the root variable, in order. The flag writes local outputs only. On fresh data keep the frozen evidence in the checkout and use the new directory as the root for these eight commands.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_belief*.py'
python -B -m belief_lab.returns_fit
python -B -m belief_lab.freeze
$root = 'reference/belief'
python -B -m belief_lab.score $root
python -B -m belief_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m belief_lab.sensing $root
python -B -m belief_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& 'C:/omninverse/python.bat' -B -u belief_replay.py $root
python -B -m belief_lab.release $root
```

### Why launch the replay through Isaac Sim?

The [runtime entry point](../belief_replay.py) loads the same Kit packages as the collector before invoking the [frozen verifier](../belief_lab/replay.py). This is a reconstruction of decisions from recorded sensor pixels, joint encoders and prior impulses. The verifier compares shortlist indices, nominal actions, visual vetoes, servo events and requested feedback. The independent full-policy repeats test a different property by generating fresh observations.

A standalone analysis interpreter selected index 3 instead of 4 on qualification High 002, push four. The two candidate queues had the same two commands, and their computed fees differed at floating-point rounding scale. The verifier rejected this run. The Isaac Sim interpreter reproduced the logged index under the original check. Use the native command above for exact index comparisons. No trial was replaced to resolve this discrepancy.

## Collect a new physical panel

Use an unused output directory and keep the frozen model files in the checkout. For a short smoke test run only `smoke` on Low with `--count 1`. Smoke reuses an old layout and cannot enter the published scores.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new152'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate') {
    $extra = @()
    if ($block -eq 'paired') { $extra = @('--studio') }
    foreach ($s in 'low','high','west','east') {
        $dest = "$root/$block/$s"
        & $sim -B -u belief_franka.py $block --out $dest --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
```
