# V165 · Replaying the third contact through the last move

[Recorded assignments](../reference/carry/branches/audit.json) · [Branch runner](../carry_lab/branches.py) · [Prefix checks](../carry_lab/interventions.py) · [Causal value model](CARRY_RETURNS.md)

The historical V164 full panel supplied 76 of 108 starts. Each had a directly accepted second approach and a third command with another feasible, unblocked candidate on the same body. The selected alternative maximizes the Euclidean distance between the four nominal paddle coordinates with a minimum separation of 2 mm. Selection ignores the final outcome.

Each arm begins with a world rebuild. We replay recorded drive commands for the initial probe, then use the archived camera observations for push two. Computed servo requests must match within 10⁻⁸ m. The simulator measures new states, joint positions, tool trajectories and impulses. The prefix fingerprint includes the physical and sensory history, including explicitly reused images. The intervention changes the third command and allows the approach check to refuse it. V164 controls all remaining actions with fresh images. We run both assignments twice, reversing their order. Repeated runs remain in the same split.

The recorded outcomes include forward and transverse error at each stop and the largest neighbor displacement over all physical ticks so far. When a later approach aborts, the last outcome includes its withdrawal through the end of the recording. The aborted approach does not consume another push.

## Results

All 304 physical continuations matched the prefix and executed the intended contact. There were 85 one-stroke, 66 two-stroke and 153 three-stroke continuations. The table includes both runs of each assignment.

| Scene | Paired runs | V164 passes | Alternative passes | V164 violations | Alternative violations |
|---|---:|---:|---:|---:|---:|
| Low | 30 | 13 | 12 | 4 | 5 |
| High | 42 | 24 | 20 | 0 | 0 |
| West | 40 | 24 | 20 | 1 | 3 |
| East | 40 | 30 | 26 | 2 | 2 |
| Total | 152 | 91 | 78 | 7 | 10 |

Taking the most separated alternative recovered six passes and lost 19. Of 152 distinct repeated actions, 143 kept the same pass flag. The largest difference in final error was 23.31 mm. V164 controls the continuation in this experiment. The alternatives can differ from the fee ablation actions in the original V164 study.

## Reproduction

Run from the repository root. The first two commands validate the published archive. To obtain new trajectories, use an unused output directory and the same Isaac Sim environment used by the [previous experiment](EVIDENCE_CONTROL.md). The new trajectories may differ after the fork.

```powershell
python -B -m unittest discover -s tests -p 'test_carry_interventions.py'
python -B -m carry_lab.interventions
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u carry_branch.py --model $model --split $s --out "runs/new165/$s" --renders 6
    if ($LASTEXITCODE) { throw $s }
}
python -B -m carry_lab.interventions --root runs/new165 --publish
```
