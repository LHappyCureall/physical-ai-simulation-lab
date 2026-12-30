# V145 · Can we restart a push without changing the collision?

[Reset comparisons](../reference/repeat/tapes.json) · [History reconstruction](../reference/repeat/prefix.json) · [Physics replay](../repeat_lab/prefix.py)

**All 36 reconstructed second pushes matched the uninterrupted run at every recorded tick.** Rebuilding the scene and writing the state at the end of the probe also produced repeatable trajectories, but these diverged from the uninterrupted runs by up to 13.84 mm. Repeatability and fidelity to the original trajectory need separate checks.

## What changed

The [V144 ablations](BRAKE_RESULTS.md#what-do-the-physical-controls-establish) diverged even when no intervention fired. Here we remove planning and camera noise from the comparison. We take the first two nominal commands of each of those 12 full-policy recordings and re-execute them in Isaac Sim. The paddle follows the nominal path with no visual offsets. The simulator records the nine joint position targets at 240 Hz. The uninterrupted push and every alternative in each experiment use the same second tape. We never overwrite an object state during a scored stroke.

| How we return to the post-probe state | Layouts with three mutually identical repeats | Largest within-layout difference | Largest angle difference | First repeat identical to uninterrupted stroke |
|---|---:|---:|---:|---:|
| Write the checkpoint | 0/12 | 20.69 mm | 39.23° | 0/12 |
| Separate bodies for four ticks before writing | 0/12 | 17.81 mm | 32.57° | 0/12 |
| Rebuild PhysX, configure, write the checkpoint | 12/12 | 0 mm | 0° | 0/12 |
| Rebuild PhysX, configure, execute the probe tape | 12/12 | 0 mm | 0° | 12/12 |

The [checkpoint](../repeat_lab/reset.py) includes object poses and velocities, masses, inertia tensors, fixed friction metadata, arm joints and velocities, position and speed targets, the command buffer and the double precision IK integrator. The separation test moves the three bodies out of contact with the table and each other while the arm is parked. The [cold reset](../repeat_lab/cold.py) recreates all articulation, rigid body and contact tensor views after resetting the Isaac World.

The first three rows use one set of uninterrupted references. The last row generates its own uninterrupted reference from a new world per case, restoring identical history before every comparison. The two reference tapes need not match across experiments. Each layout has three repeats per condition, yielding 36 within-condition comparisons per row. Each comparison checks all sampled object states, measured joints, tool centers and hand and pair impulses for numerical equality. Maximum position and rotation differences include all three objects at all times. Rotation uses the shortest angle between unit quaternions. The [raw audit](../repeat_lab/tape_audit.py) also reports impulse error and mismatch ticks using a 10⁻⁶ N s contact threshold.

Replaying a probe consumes additional simulation time. This experiment has no direct access to internal PhysX contact caches and does not identify a specific cache as the sole cause of drift. Exact recovery here is limited to this CPU PhysX setup and these tested histories. Repeating a feedback policy with fresh images is a separate test.

## Reproduce

Use the [analysis environment](../CONTRIBUTING.md) to audit the published traces.

```powershell
python -B -m repeat_lab.tape_audit
python -B -m repeat_lab.prefix_audit
python -B -m unittest discover -s tests -p test_repeat_reset.py
```

To run the physical experiment again, use an unused folder, a local Isaac Sim 6.2 installation and the [Panda asset](PANDA.md). The model argument keeps the standard launcher interface. There is no network inference in the tape loop.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/new145'
$model = 'reference/rescue/learning/weights.npz'
foreach ($step in 'restart','cold','prefix') {
    $block = if ($step -eq 'restart') { 'tapes' } else { $step }
    foreach ($s in 'low','high','west','east') {
        $folder = "$root/$block/$s"
        & $sim -B -u "repeat_$step.py" --split $s --out $folder --model $model --renders 6
        if ($LASTEXITCODE -or (Get-Content "$folder/complete.txt" -Raw).Trim() -ne 'OK') { throw $folder }
    }
}
python -B -m repeat_lab.tape_audit --root $root --publish
python -B -m repeat_lab.prefix_audit --root $root --publish
```
