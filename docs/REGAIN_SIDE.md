# V174 · Can the next contact correct a sideways miss?

[Response model](../regain_lab/side.py) · [Historical fit](../reference/regain/side/fit.json) · [Matched contacts](../reference/regain/side/branches.json) · [Physical replays](../reference/regain/branches/audit.json)

A straight push often produces a sideways response. We estimate both components of the target's displacement from the current RGB-D pose and a proposed paddle stroke. The eventual objective still requires a target error of at most 10 mm and a maximum neighbor excursion of at most 20 mm over the entire episode.

## Identification

The task axes point from the initial observed center toward the goal and to its left. Each command has its own forward and left axes. A 44-column design relates the response in the command frame to travel, off-center contact, alignment, yaw harmonics, nearby bodies, estimated friction and interactions. Ten iteratively reweighted ridge solves reduce the influence of residuals above 10 mm. The label uses the settled position in PhysX relative to the starting observation. Only executed target strokes after the initial probe supply labels.

Training used 1,130 strokes from V152, V156, V160 and V164. V168 selected the regularization coefficient of 0.5. V172 supplied 291 retrospective checks. The straight forecast uses the learned forward component and zero transverse motion in the command frame. All errors below are measured along the task's lateral axis.

| Contacts | Count | Zero motion | Straight forecast | Two components |
|---|---:|---:|---:|---:|
| Historical V172 | 291 | 10.48 mm | 7.05 mm | 5.01 mm |
| Supported recovery subset | 133 | 7.88 mm | 4.86 mm | 4.20 mm |
| Repeated third pushes | 296 | 9.86 mm | 5.49 mm | 4.79 mm |

After two pushes, the planner can consider eight headings on both sides of the residual direction, each at three offsets. It checks the workspace, approach and target-first sweep. It requires a predicted lateral improvement above 2 mm, a lower combined miss and leverage within the 97.5th percentile of training. At most two headings at least 15° apart enter the next screen. The online controller also requires 10–90 mm remaining distance, more than 6 mm lateral error, less than 19 mm drift and at most 4 mm height change. A bounded surcharge of at most 2 mm prices forecast misses and lack of support.

## Why one-step progress can mislead

V172 provided 76 starts with a reproducible approach and two distinct actions available on push three. We restored both interventions twice from each common history. The order switches between repetitions. All 152 pairs passed the physical and sensor prefix checks. Of 152 duplicated action outcomes, 146 agreed on joint success. The other six remain in the analysis.

Two starts proposed neighbor motion. The remaining 74 supplied 148 pairs of target strokes. A diagnostic selector minimized predicted distance after the third push plus 0.35 times absolute lateral miss. It preferred the alternative 70 times. Measured one-step cost improved in 50 and worsened in 20, a reduction of 2.46 mm averaged over all 148 pairs. Yet following these choices through the recorded continuations lost six passes, gained none and added two neighbor breaches. This is why the online search retains its long-horizon verifier and safety vetoes.

These records share prior layouts, and repeated trials share a prefix. They measure responses to candidate actions. The independent performance panel uses new layouts.

## Reproduce

Run with the repository analysis environment. These commands verify the checked-in reports.

```powershell
python -B -m unittest discover -s tests -p test_regain_side.py
python -B -m regain_lab.side_fit
python -B -m regain_lab.interventions
python -B -m regain_lab.side_fit --audit
```

To collect alternative physical branches in a fresh directory, use the local Isaac Sim Python runtime with six renders per observation. The branch controller uses the frozen V172 weights. The learner never acts in this collection.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new174/branches'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($scene in 'low','high','west','east') {
    & $sim -B -u regain_branch.py --model $model --split $scene --out "$root/$scene" --renders 6
    if ($LASTEXITCODE) { throw $scene }
}
python -B -m regain_lab.interventions --root $root --publish
```
