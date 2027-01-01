# Repeating the third contact in Isaac Sim

[Archive and eligibility](../reference/pulse/branches/audit.json) · [Physical runner](../pulse_lab/branches.py) · [Trajectory checks](../pulse_lab/interventions.py) · [Rotation study](PULSE_SPIN.md)

The V168 full controller provided 68 historical starts with a direct second approach and two available third-push contacts on the same body. We chose the alternative by geometric separation before reading outcomes. Each assignment ran twice, in opposite orders within a layout. The 272 continuations cover 19 Low, 13 High, 17 West and 19 East layouts.

Every arm rebuilt PhysX and replayed the probe from drive commands. During the second stroke V168 had to reproduce the archived feedback using the original observations. The simulator generated fresh poses, joint traces and contact impulses. We compared the physical and sensory histories through the fork, then let the cameras and V168 control all subsequent pushes live. Missing approaches and replaced actions do not receive invented rewards.

The exact-prefix checks succeeded at all 68 starts. High 022, West 022 and East 007 failed the two-command inclusion check in both repetitions. The 65 retained starts provide 130 distinct interventions and 260 executions. All 130 repeated pass flags agreed. This diagnostic fixes the entire pre-intervention history. It does not measure repeatability when earlier camera streams are sampled again.

Use `python -B -m pulse_lab.interventions` to verify the archive. To repeat the study, run these commands in the repository with the configured Isaac Sim interpreter.

```powershell
$dest = 'runs/new171'
foreach ($scene in 'low','high','west','east') {
    & $sim -B -u pulse_branch.py --model reference/rescue/learning/weights.npz --out "$dest/$scene" --split $scene --renders 6
    if ($LASTEXITCODE -or (Get-Content "$dest/$scene/complete.txt" -Raw).Trim() -ne 'OK') { throw $scene }
}
python -B -m pulse_lab.interventions --root $dest --publish
python -B -m pulse_lab.interventions --root $dest
```
