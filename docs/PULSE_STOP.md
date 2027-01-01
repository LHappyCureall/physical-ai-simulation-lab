# V169 · Can Franka brake the planned stroke before a neighbor crosses 20 mm?

[Controller](../pulse_lab/stop.py) · [Historical warning audit](../reference/pulse/stop/alerts.json) · [Physical replay](../pulse_lab/isolate.py) · [16 paired results](../reference/pulse/isolate/audit.json) · [V168 failure analysis](CARRY_RESULTS.md)

On V168 East 008, the hidden-neighbor guard canceled positive feedback adjustments five physics ticks before the neighbor crossed its limit. The planned stroke still advanced. V169 limits forward speed on the **combined** path after applying the nominal motion and the rate-limited visual correction.

## What the controller sees

The controller tracks each neighbor's distance from its own initial RGB-D position. A visible measurement updates the outward radial speed in millimeters per physics tick. Speeds above 1.5 are clipped and a gap above 32 ticks resets the rate. During occlusion, the [V167 tracker](CARRY_VISION.md) reconstructs position. A hidden pose can use a previous observed speed for up to 16 ticks. It cannot create its own new speed estimate.

For each neighbor, extrapolate the current radius for the smaller of 14 ticks and the remaining push duration plus four ticks. Require that same neighbor to have traveled at least 10 mm, be moving outward at 0.19 mm per tick or more, and project to 20 mm or beyond. The inherited neighbor forecast must also reach 19 mm. These thresholds reflect a review of historical V160–V168 recordings. There is no additional trained checkpoint.

When at least 2.5 mm of nominal travel remains, the first such warning activates the brake until the lift ends. This stops new forward increments and flags the next planning decision for recovery. At 240 Hz the maximum forward step drops to 75%, 50%, 25% and then 0% of the positive part of the commanded step immediately before onset. The cap preserves transverse steering, retreat commands and lift height. Physical tracking and object inertia may still carry a neighbor beyond the threshold.

## How much lead time was available?

The audit replays archived visual observations with their original time stamps. A first crossing counts only on its own stroke. Later strokes after a violation are excluded. The final column counts latches during strokes that did not cross the limit in the historical recording.

| Panel | Earlier latch / first crossings | At least 8 ticks early | Median lead on early latches | Latch on noncrossing strokes |
|---|---:|---:|---:|---:|
| V160 | 7/9 | 5 | 50.0 ms | 11/287 |
| V164 | 9/11 | 6 | 50.0 ms | 10/314 |
| V168 | 11/14 | 9 | 62.5 ms | 5/292 |

In eight V168 cases the cap could reduce the commanded forward position by at least 1 mm before crossing on the original input tape. East 008 would latch at tick 936, 25 ticks before the recorded crossing. In West 013 the original servo had already removed almost all remaining advance, so the new cap offered negligible additional control. These are retrospective timing measurements. Only a fresh physical execution can measure what happens to the objects after a brake.

## Isolating the mechanical effect

The runner examines all 108 archived V168 challenger layouts and selects each layout's first actionable latch, regardless of success or failure. There are 16 such layouts. For each arm it rebuilds PhysX, replays the same measured probe and regenerates all earlier strokes. Both arms use the original push commands and the same archived visual correction requests at their original ticks. Only the speed cap differs. The trial ends after the selected push, lift, return to park and settling period.

The reference replay must match every recorded body state, robot joint position, tool position and contact impulse through the stop of that stroke. The limited arm must match through the intervention state and all preceding impulses. The verifier independently rebuilds the corrected Cartesian requests and checks the cap against the saved setpoints. Peak displacement includes the probe and all earlier motions. Distance to goal is scored after settling. Later feedback is held to the original tape even when the motion diverges, so this experiment isolates the actuator effect and cannot estimate closed-loop task success.

## What changed in the 32 PhysX executions?

**Four of 11 original violations cleared, with no new violations.** The mean peak neighbor displacement fell by 1.20 mm across the 16 paired layouts. The target finished an average of 4.40 mm farther from its goal after the selected stroke. All 16 original runs matched their archived trajectories exactly. All 16 limited runs matched through the intervention state.

| Scene | Layouts | Breaches, original → limited | Mean peak drift (mm) | Mean goal distance (mm) |
|---|---:|---:|---:|---:|
| Low | 5 | 2 → 1 | 20.68 → 20.30 | 21.57 → 22.17 |
| High | 1 | 1 → 0 | 20.23 → 17.88 | 34.09 → 40.04 |
| West | 5 | 4 → 3 | 24.90 → 23.49 | 16.43 → 17.68 |
| East | 5 | 4 → 3 | 20.93 → 19.34 | 17.11 → 28.15 |
| All | 16 | 11 → 7 | 22.05 → 20.85 | 19.35 → 23.75 |

Low 018, High 003, West 000 and East 008 stayed within 20 mm under the cap. The target ended farther from its goal in all four. In [East 008](../reference/pulse/isolate/east/manifest.json), the cap took effect at tick 936. The neighbor peaked at 16.11 mm, down from 20.47 mm. Goal distance increased from 9.98 to 21.46 mm. The brake alone left the target outside the 10 mm tolerance.

East 003 shows why lead time alone is insufficient. The latch preceded the violation by nine ticks, yet both arms crossed the limit at tick 966. The cap reduced the commanded forward position by up to 29.81 mm and the target stopped 55.60 mm from its goal. The next decision must account for the remaining displacement and whether the arm can safely approach again. Testing that recovery requires the independent closed-loop panel.

## Reproduction

Run from the repository root. All three verification commands use CPU only. Set `$sim` to the Isaac Sim Python launcher. Physical collection requires a fresh output directory. The runner checks the original proposal checkpoint and reads the archived decisions without rerunning learned planning.

```powershell
python -B -m unittest discover -s tests -p test_pulse_stop.py
python -B -m pulse_lab.stop_fit
python -B -m pulse_lab.isolate
```

To collect new paired replays, use a separate directory.

```powershell
$dest = 'runs/new169'
foreach ($scene in 'low','high','west','east') {
    & $sim -B -u pulse_stop.py --model reference/rescue/learning/weights.npz --out "$dest/$scene" --split $scene --renders 6
    if ($LASTEXITCODE -or (Get-Content "$dest/$scene/complete.txt" -Raw).Trim() -ne 'OK') { throw $scene }
}
python -B -m pulse_lab.isolate $dest --publish
python -B -m pulse_lab.isolate $dest
```

For later independent evaluations, `python -B -m pulse_lab.stop_fit --audit reference/pulse` checks warnings and capped paths on the live challenger. Use `--publish` once to create the audit in a fresh scored run. A latch without a later breach during active control could reflect a prevention or a false alarm. This count alone cannot distinguish them.
