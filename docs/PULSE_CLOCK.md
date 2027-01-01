# V170 · When should Franka take the next image?

[Scheduler](../pulse_lab/clock.py) · [Fit](../reference/pulse/clock/fit.json) · [Paired Isaac Sim measurements](../reference/pulse/images/pairs.json) · [Reproduction code](../pulse_lab/clock_pair.py)

The camera originally took its first feedback image 48 physics ticks into push two. Several historical contacts started at tick 38. We asked whether moving the extra frames earlier could shorten the delay without increasing the number of exposures.

## Learning the exposure schedule

We used 324 archived second strokes from V152, V156 and V160. Training labels concentrate mass at the first significant hand impulse, during sustained contact, on increasing neighbor displacement below the safety threshold and on target travel. A tick's impulse is observable only from the following tick. We value the first available image after each event with an exponential decay of six ticks.

At execution the predictor uses the planned push vector, duration, target or neighbor selection and probe estimates of mass and friction. A validation sweep on V164 selected 24 neighbors. The scheduler starts with the original required samples and greedily places the same number of extra images on a four-tick grid. A change is possible only on a second push that already requested extra images. The scheduler has no access to realized impulses or future motion.

## Physical comparison at fixed frame count

All 48 V168 second pushes with extra frames had a directly accepted approach. We rebuilt each world twice, replayed the same probe and issued that accepted command under both schedules. Both controllers ran the original V168 servo with new images. Order alternated within scene. We verified the physical prefix up to the first possible changed sample, replayed feedback from measured poses and checked the actual exposure counts.

| Measurement | Midpoints | Retimed |
|---|---:|---:|
| RGB-D exposures | 785 | 785 |
| Mean first-contact wait | 32.73 ms | 5.99 ms |
| Mean distance to goal after settling | 34.25 mm | 34.32 mm |
| Mean absolute lateral error | 14.35 mm | 14.42 mm |
| Mean peak neighbor displacement | 8.37 mm | 8.43 mm |
| Strokes over 20 mm | 3 | 4 |

The 95% scene-stratified paired bootstrap interval for the change in final distance spans −0.18 to +0.35 mm. Earlier sensing did not establish better precision. High 003 ended with peak drift just under 20 mm under the midpoint schedule and just over under the learned schedule. Each run ends after the second push. There is no later recovery in this test.

## Reproduce

Verify the published results with `python -B -m pulse_lab.clock_fit`, `python -B -m pulse_lab.clock_pair` and `python -B -m unittest discover -s tests -p test_pulse_clock.py`. Use a fresh directory to collect new recordings.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = 'runs/new170'
foreach ($scene in 'high','low','west','east') {
    & $sim -B -u pulse_clock.py --model reference/rescue/learning/weights.npz --out "$dest/$scene" --split $scene --renders 6
    if ($LASTEXITCODE -or (Get-Content "$dest/$scene/complete.txt" -Raw).Trim() -ne 'OK') { throw $scene }
}
python -B -c "from pathlib import Path; from pulse_lab.clock_pair import audit; audit(Path('$dest'), publish=True)"
```
