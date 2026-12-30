# V143 · How much of the second push is necessary?

[Physical fork code](../brake_lab/branches.py) · [Recorded outcomes](../reference/brake/branches/audit.json) · [Risk-sensitive policy](BRAKE_POLICY.md)

The original V140 controller failed every source layout selected here. Each source had an executed second push longer than 30 mm, one descent check on that push and no previous drift violation. We gave priority to second-push breaches, then later breaches and larger second-push drift. Each of four families supplied five starts. These historical failures do not belong to the V144 test panel.

## Restore once per branch

We load the resting state at the end of the original probe, including poses, linear and angular velocities, parked joints, goal, materials, impulse history, camera image and registered poses. Each continuation starts from a fresh scene configuration. The simulator's internal contact caches are lost. Joint rates start at zero and the targets match the measured joints. The recorded baseline is therefore a related historical observation. All comparisons below use the newly rerun center branch as their reference.

For push two we hold start point and duration fixed, set the endpoint to the recorded one or shorten its travel by 10 or 20 mm, and keep the original guide. The servo may still steer. This changes speed as well as length. The experiment perturbs a historical command after initial search in simulation. The approach check stays active, and the original V140 planner controls the remaining pushes. Order rotates by start. We verify the issued action, restored state, camera, joints, complete clocks, input hashes and maximum neighbor travel from the original reset, including the shared prefix.

## Outcomes

All 20 starts produced three accepted and executed variants. Across 60 continuations the maximum entrywise physical state discrepancy at restore was below 1.2 × 10⁻⁷ in simulator units.

| Push-two request | Joint passes | Drift violations | Mean final miss |
|---|---:|---:|---:|
| Original | 4/20 | 4 | 19.78 mm |
| 10 mm shorter | 4/20 | 6 | 18.07 mm |
| 20 mm shorter | 6/20 | 5 | 20.42 mm |

Shortening rescued **three of 16** failed center reruns. East 017 reached 7.50 mm with the 20 mm trim versus 46.49 mm at center. East 022 needed the 10 mm trim. Its other two runs missed by over 45 mm. In West 011 the original passed and the 10 mm trim moved a neighbor 26.72 mm. Always trimming by 20 mm produced the largest average final miss and one more violation than the center.

A rescue means at least one shortened command passed on a start where the center rerun failed. That count is an upper bound for a chooser restricted to the recorded alternatives. It uses hindsight. The learned policy has a separate held-out comparison. No branch is selected from the new evaluation layouts.

## Reproduce

From an analysis environment with NumPy, verify the published continuations with `python -B -m brake_lab.branches`. For fresh physical measurements use an empty output directory.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new143'
if (Test-Path -LiteralPath $dest) { throw 'Choose a new destination' }
foreach ($family in 'low','high','west','east') {
    & $sim -B -u brake_branch.py --split $family --out "$dest/$family" --model $model
    if ($LASTEXITCODE) { throw "Check $family" }
}
python -B -c "from pathlib import Path; from brake_lab.branches import audit; audit(Path('runs/new143'),publish=True)"
```

Different releases or devices may change the trajectories. The audit records a new set of checksums without changing the published inputs.
