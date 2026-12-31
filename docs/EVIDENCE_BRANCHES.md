# V161 · Repeating the third contact

[Schedule](../evidence_lab/branches.py) · [Physical continuation](../evidence_lab/contact.py) · [Audit](../evidence_lab/interventions.py) · [Pair records](../reference/evidence/branches/audit.json)

The historical V160 full panel supplies 83 of 108 starts. Each has a directly accepted second approach and an executed third stroke with a feasible, unblocked alternative on the same body. The alternative maximizes Euclidean separation in the four paddle start and end coordinates, with a 2 mm minimum. No outcome enters this selection.

We rebuild the world, replay the probe drives and repeat the second stroke with its archived observations. Every new correction must match the saved request within 10⁻⁸ m before applying the saved value. The robot and object trajectories, impulses and commands through push two must match exactly. A separate fingerprint covers the full physical and sensory prefix including deliberately reused images. We then assign either the archived proposal or its alternative. The approach check remains active. New images drive the rest of the trajectory under V160. A replaced assignment is excluded from paired learning and both recordings are retained.

Each action runs twice. The first arm alternates by source parity, then the order reverses for replication. Every fourth start within a scene is withheld. The unit for learning and resampling is the original layout. A return contrast includes subsequent closed-loop responses. It estimates a local effect of the assigned third command under that continuation policy.

## Observed effects

All 332 trajectories matched the archived prefix. West 026 lost the assigned contact during both rounds. The other 82 starts supplied 164 valid pair comparisons. These counts include both rounds.

| Scene | Comparisons | Original passes | Alternative passes | Original breaches | Alternative breaches |
|---|---:|---:|---:|---:|---:|
| Low | 36 | 26 | 22 | 4 | 3 |
| High | 44 | 30 | 20 | 0 | 4 |
| West | 48 | 37 | 34 | 2 | 6 |
| East | 36 | 32 | 30 | 0 | 0 |
| All | 164 | 125 | 106 | 6 | 13 |

Taking the most separated safe proposal rescued 3 executions and lost 22. Of 164 unique repeated commands, 161 retained their pass flag. The largest change in final distance for an identical command was 6.06 mm. On High 023 the nominal push kept peak drift at 12.07 and 11.22 mm. The alternative reached 32.80 and 32.48 mm, exceeding the 20 mm limit twice. This historical example first enters the third training round. The retained second-round actor had not seen it.

## Reproduction

Run from the repository root. The first two commands validate the published archive. To obtain new trajectories, use an unused output directory and the same Isaac Sim environment used by the [previous experiment](CHOICE_CONTROL.md). The new trajectories may differ after the fork.

```powershell
python -B -m unittest discover -s tests -p 'test_evidence_interventions.py'
python -B -m evidence_lab.interventions
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u evidence_branch.py --model $model --split $s --out "runs/new161/$s" --renders 6
    if ($LASTEXITCODE) { throw $s }
}
python -B -m evidence_lab.interventions --root runs/new161 --publish
```
