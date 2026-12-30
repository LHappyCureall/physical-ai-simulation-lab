# V153 · Can a different second or third push repair a failure?

[Executed alternatives](../reference/steady/branches/audit.json) · [Branch selection](../steady_lab/branches.py) · [Physical replay](../steady_lab/contact.py) · [Audit](../steady_lab/interventions.py)

We revisited the high-friction scene of [V152](BELIEF_RESULTS.md), where four layouts previously passed by V148 had regressed. A different third command recovered two of the recorded decisions in this experiment. A second-command change helped one case and hurt another. These are targeted training interventions, separate from the next independent evaluation.

## Matching physical histories

Each branch starts in a new Isaac Sim world. We reissue the recorded nine-axis position targets for the first push, check all ten fields of the parked state, and require an exact match to the joint, tool, object and contact samples. The decision images through the probe come from the archive.

For a third-push intervention we also run push two physically. The recorded preflight and servo observations supply the policy input. The computed feedback must match the archived request within 10⁻⁸ m before the saved request drives the arm. The newly executed object states, joint and tool traces, contact impulses and feedback commands must equal the recorded samples before live observations resume. The audit hashes the complete physical and sensory prefix of both continuations, including the archived observations that were intentionally reused. This tests restoration of a specific recorded history. Freshly rendered camera pixels can differ on an independent run.

At the chosen decision we compare the original proposal with the most separated feasible alternative on the same body. Separation is the Euclidean difference of four planar coordinates, the paddle start and end. The minimum is 2 mm. Both commands must pass the same approach and clearance checks. After the assignment the original V152 policy replans freely under fresh camera feedback. Any replaced or unexecuted intervention loses eligibility. We alternated execution order over the pairs.

## Findings on 48 executions

The 24 pairs came from 17 archived layouts. High 005, 007 and 010 are reserved for both horizons. No training decision uses these three layouts. Other eligible decisions prioritize V152 failures, then prior regressions and layout index. The two horizons share some physical tasks. The 24 pairs are not independent estimates of overall task success.

| Intervention | Verified pairs | Target contacts | Separation range | Nominal passes | Alternative passes |
|---|---:|---:|---:|---:|---:|
| Push 2 | 12 | 12 | 11.27–67.19 mm | 6 | 6 |
| Push 3 | 12 | 10 | 6.00–174.39 mm | 4 | 6 |

All 48 trajectories stayed within the 20 mm displacement limit. None of the assigned contacts was replaced. Nominal outcomes are those of the new continuation following the replayed history. They may differ from the original V152 outcomes.

| Scene and decision | Goal error, nominal → alternative | Peak drift, nominal → alternative |
|---|---:|---:|
| High 018, push 2 | 15.51 → 8.53 mm | 16.70 → 14.63 mm |
| High 015, push 2 | 7.89 → 14.10 mm | 15.96 → 15.78 mm |
| High 001, push 3 | 11.61 → 7.95 mm | 17.26 → 19.17 mm |
| High 008, push 3 | 14.81 → 7.68 mm | 17.42 → 18.02 mm |

These four changes motivate a policy that can keep the original action when evidence for switching is weak. The full audit includes the remaining distance after every push, command, predicted features and multi-step return for each arm. The interventions were deliberately selected from feasible alternatives. They say little about states with no available candidate.

## Reproduce

From the repository root with the [analysis environment](../CONTRIBUTING.md), run `python -B -m steady_lab.interventions` to check every published pair and compare the results with the audit. Recollect new executions in an unused directory with the same Isaac Sim installation and historical V152 records.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new153'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($stage in 'second','third') {
    $dest = "$root/$stage/high"
    & $sim -B -u steady_branch.py $stage --model $model --split high --out $dest --renders 6
    if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $stage }
}
python -B -m steady_lab.interventions --root $root --publish
```

The two complete stage folders are required to produce a new audit. The publish flag writes a local file only.
