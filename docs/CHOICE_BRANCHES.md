# V157 · Replaying the third push across four scenes

[Source selection](../choice_lab/branches.py) · [Contact replay](../choice_lab/contact.py) · [Verification](../choice_lab/interventions.py) · [All 87 pairs](../reference/choice/branches/audit.json)

We used the historical V156 paired panel for training. Out of its 108 candidate-controller executions, 71 reached a third command with a same-body alternative at least 2 mm away in the four-dimensional space of paddle start and end coordinates. The second stroke must have passed the approach check directly. We include every eligible case, independent of whether the original attempt succeeded.

## Same state, different contact

For each arm the simulator rebuilds the world and executes the saved nine-axis drive sequence through the probing stroke. We replay push two under its archived visual observations and verify the computed servo requests to within 10⁻⁸ m before applying the stored values. Tool, joint, object, action and impulse samples are measured again. The [history check](../steady_lab/interventions.py) compares the complete physical and sensory prefix through the fork, including the observations deliberately reused from the recording.

On the third push one arm takes the original V156 proposal and the other takes the most separated same-body alternative that passed the same safety checks. Both continue under V156 with fresh camera exposures. The approach can still reject a command. The first four source IDs per scene are repeated in reverse treatment order to measure run-to-run variation. This yields 142 primary trajectories and 32 additional trajectories. We reserve every fourth source in each scene, starting with the fourth. A repeat never crosses partitions.

## Measured outcomes

All 71 distinct histories matched the archive. On High 014 the final approach replaced an assignment. We preserved both recordings and excluded this pair from learning. The remaining 70 distinct decisions include 66 target contacts and four neighbor contacts.

| Family | Valid first pairs | Original passes | Alternate passes | Original breaches | Alternate breaches |
|---|---:|---:|---:|---:|---:|
| Low | 18 | 10 | 8 | 2 | 0 |
| High | 18 | 12 | 10 | 1 | 0 |
| West | 17 | 10 | 13 | 0 | 1 |
| East | 17 | 13 | 13 | 0 | 0 |
| Total | 70 | 45 | 44 | 3 | 1 |

A different contact rescued West 006, 012 and 025 and East 021. It lost Low 008 and 014, High 006 and 011, and East 008. The change in contact can alter every later command. The return covers the executed continuation. These comparisons estimate local effects on selected historical states.

The 16 repeated pairs produced the same pass flags for all 32 repeated commands. The largest change in terminal goal distance was 2.23 mm. There are 86 valid pairs for policy analysis with repeat observations grouped by source. Success requires a final distance at most 10 mm and both neighbors to stay within 20 mm of their reset positions at every physical tick.

## Reproduction

Run from the repository root. The first two commands validate the published archive. To obtain new trajectories, use an unused output directory and the same Isaac Sim environment used by the [previous experiment](STEADY_CONTROL.md). The new trajectories may differ after the fork.

```powershell
python -B -m unittest discover -s tests -p 'test_choice_interventions.py'
python -B -m choice_lab.interventions
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u choice_branch.py --model $model --split $s --out "runs/new157/$s" --renders 6
    if ($LASTEXITCODE) { throw $s }
}
python -B -m choice_lab.interventions --root runs/new157 --publish
```
