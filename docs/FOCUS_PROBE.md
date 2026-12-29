# V129 · What can the second camera recover?

[Probe data](../reference/focus/probe/) · [Measurements](../reference/focus/probe/audit.json) · [Camera and fusion](../focus_lab/view.py) · [Protocol](../focus_lab/probes.py)

Two runs of the same probe can produce different object positions even with identical nominal layouts. This experiment repeats the first push on historical starts and examines the next approach from an additional camera. The robot gets RGB-D and joint measurements. Simulator poses are used for reset and scoring only.

## Physical repeats

We revisited cases 000–005 in each of the four V128 scene families. Both repeats start with fresh images and use the inherited probe policy. We measure the greatest horizontal gap between corresponding bodies after the probe for each of 24 pairs.

| Measurement | Mean | P95 | Maximum |
|---|---:|---:|---:|
| Position gap between two executions | 0.382 mm | 0.983 mm | 2.747 mm |
| Position estimation error, first post-probe image | 0.071 mm | 0.167 mm | 0.393 mm |
| Position estimation error, three images | 0.069 mm | 0.173 mm | 0.395 mm |
| Position error of 40 recovered poses on descent | 0.517 mm | 0.708 mm | 0.750 mm |

At rest we acquire two more top views without stepping physics. We combine mutually consistent poses within 1.5 mm and 5° using median position and sign-aligned quaternions. The three-exposure estimate changed very little and its upper tail worsened slightly. Repeated registration cannot undo differences in physical motion.

## During descent

We move the paddle toward the archived second contact for that layout, stop 44 ticks into descent and read both calibrated cameras. The second view is oblique, 512 × 320, with independent intrinsics and extrinsics. Registration fits the scanned shape to each visible painted top face. A missing top-view pose can be filled from the second camera if the result is within 12 mm of the pose before descent. Visible top-view estimates remain unchanged.

Of 144 possible body poses across 48 approaches, the top view recovered **102**. Adding the oblique view raised this to **142**. These are development runs on known layouts. No second horizontal push is executed. The V132 evaluation uses new layouts, a shared physical first push and an acquisition rule that requests the second image only when the top view is incomplete.

## Reproduce

From the repository root, verify the published captures with `python -B -m focus_lab.probes` and test the sensor code with `python -B -m unittest discover -s tests -p 'test_focus_view.py'`. For new captures, use a fresh directory with the simulator set up as in the [V128 instructions](DESCENT_CONTROL.md#reproduce).

```powershell
$sim = 'C:/omninverse/python.bat'
foreach ($scene in 'low','high','west','east') {
    & $sim -B -u focus_probe.py --out "runs/repeat129/$scene" --split $scene --model reference/rescue/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Probe failed on $scene" }
}
python -B -c "from pathlib import Path; from focus_lab.probes import measure; print([len(measure(p)) for p in Path('runs/repeat129').iterdir()])"
```
