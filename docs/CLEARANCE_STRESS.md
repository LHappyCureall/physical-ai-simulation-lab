# V61 · Can a different descent restore the first push?

[Historical diagnosis](BUDGET_PROBE.md) · [Guard](../clearance_lab/probe.py) · [Intervention](../clearance_lab/stress.py) · [Audit](../clearance_lab/stress_audit.py)

## Results on the eight historical failures

**All eight plain attempts repeated the early contact. All eight guarded attempts cleared the descent and touched the target during the horizontal push.** Both variants issued every probe. The guard changed all eight commands. Six plain probes moved the target less than 10 mm. The shortest guarded movement was 40.87 mm. Median accumulated target impulse fell from 119.196 to 0.198 N·s.

Seven guarded probes made more progress toward the goal, with a median within-pair gain of **47.81 mm**. High 005 made 1.78 mm less progress under the guard. The largest guarded neighbor displacement, 11.78 mm in [High 024](../reference/clearance/stress/high/guarded-024.json), illustrates the trade-off. A successful side push can move another object even when the paddle never touches that neighbor directly.

Each entry in the table gives **plain / guarded**. The near gap uses measured poses. Negative progress means the target finished farther from the goal. See the [full per-run report](../reference/clearance/stress/scores.json) for source hashes and command coordinates.

| Layout | Estimated start gap (mm) | Measured near gap (mm) | Target impulse (N·s) | Progress (mm) |
|---|---:|---:|---:|---:|
| Low 000 | 1.77 / 9.69 | −0.85 / 7.00 | 113.283 / 0.204 | 0.11 / 40.87 |
| High 005 | 2.73 / 8.73 | −0.11 / 5.84 | 1.188 / 0.235 | 50.76 / 48.98 |
| High 024 | 1.76 / 9.68 | −0.88 / 6.97 | 140.168 / 0.342 | 0.02 / 52.86 |
| West 002 | 0.56 / 8.48 | −2.07 / 5.77 | 118.630 / 0.181 | −3.55 / 47.12 |
| West 003 | 1.83 / 9.77 | −0.82 / 7.04 | 118.957 / 0.190 | 0.14 / 46.43 |
| West 006 | 0.46 / 8.38 | −2.21 / 5.65 | 120.848 / 0.312 | 0.14 / 47.00 |
| West 007 | 0.47 / 8.39 | −2.05 / 5.78 | 119.435 / 0.193 | −21.22 / 47.86 |
| West 023 | 0.42 / 8.34 | −2.24 / 5.59 | 120.158 / 0.153 | 0.01 / 48.77 |

Across all pairs the settled physical reset positions differed by less than 0.001 mm. Observed poses could differ by up to 0.082 mm and 0.133°. The plain and guarded trials therefore use closely matched physical conditions with independent visual measurements.

## Selection and controls

The [V60 probe study](../reference/budget/probe.json) found eight layouts where both controllers touched the target while descending. They span Low 000, High 005 and 024, and West 002, 003, 006, 007 and 023. This stress test selects all eight. These layouts were used to develop the guard and contribute **zero additional independent test layouts** to [V64](CLEARANCE_RESULTS.md).

Each pair starts from the same [V60 scene definition](../budget_lab/robot.py), goal, target mass and material parameters. For every family the scene is built from index zero, preserving the reference inertia used when rescaling to each target mass. The arm and objects reset and settle before **each** attempt. Both attempts use the same calibrated tile scan and acquire separate overhead RGB-D observations. The order alternates across the eight pairs so each policy runs first four times.

* **Plain** requests the V60 full controller's usual opening action, with empty history and its original five-push planning budget.
* **Guarded** applies the V61 screen to the same controller's fresh proposal. It can move the start, alter the end or duration, choose another ray or decline the probe if it cannot find clearance.

The [shared execution code](../refine_lab/arm.py) allows one stroke. Both policies use the V60 open-loop servo for this stroke. The robot parks and observes the settled scene, with no subsequent planning. The experiment evaluates the whole guard, including its ranking of alternate commands. It cannot isolate the margin alone or estimate the impact on five-push success.

## Measurements

The audit checks the archived contact flags against the historical 240 Hz hand impulse traces. For new executions it reconstructs each decision from RGB-D and the goal, then checks physical readback, trajectory continuity, commands and impulse totals. Commanded gaps use estimated upright footprints. Measured gaps use all three objects' full rigid poses and reconstruct the paddle orientation from seven Panda joints. Near height covers samples where paddle bottom minus object top is at most 2 mm. The gap is the smallest projected separating-axis margin from descent start through the state before first contact or the horizontal stroke, whichever starts earlier.

An early contact requires a hand normal impulse above 10⁻⁷ N·s on any object during approach or descent. Target impulse sums normal magnitudes over the entire stroke. A high impulse reaches 1 N·s. A short motion is under 10 mm of settled target displacement. **Progress** is the reduction in horizontal distance to the goal and can be negative. Neighbor drift uses the largest displacement from either neighbor's settled start at any physics tick. If the guard refuses a command, the audit retains that refusal and excludes the pair from counts of prevented contacts.

## Reproduction

Use the [analysis environment](../requirements-world.txt) from the repository root to verify the captures and run the tests.

```sh
python -m clearance_lab.stress_audit reference/clearance/stress
python -m unittest discover -s tests -p "test_clearance_stress.py"
```

To capture fresh trials with [Isaac Sim](PANDA.md), use an empty output location and the archived V60 checkpoint. The historical V60 paired records must be present for the selection audit. Fresh rendering and settling can yield slightly different readings.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/budget/learning/round2/weights.npz'
$work = 'runs/v61-stress'
foreach ($split in 'low','high','west') {
    & $sim -B -u clearance_stress.py --model $model --out "$work/$split" --split $split
    if ($LASTEXITCODE -ne 0) { throw "V61 stress capture failed for $split" }
}
python -m clearance_lab.stress_audit $work --publish
python -m clearance_lab.stress_audit $work
```
