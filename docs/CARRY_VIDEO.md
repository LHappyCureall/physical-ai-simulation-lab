# V168 · How much can Franka correct during a push?

[Watch the five films](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html#film) · [Controller protocol](CARRY_CONTROL.md) · [Recording index and hashes](../reference/carry/film-index.json) · [Paired scores](../reference/carry/scores/paired.json)

On **High 016**, Franka requested an additional 3.00 mm forward and 1.20 mm left while pushing the target. On **East 008**, the camera lost sight of two objects. The controller estimated a neighbor was moving too far and blocked further positive forward adjustments. The neighbor crossed the limit five physics ticks later.

[![High 016 at tick 965. A yellow arrow shows the direction of the requested two-axis adjustment.](../reference/carry/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=joint#film)

## Two decisions to inspect

**[High 016 · Two-axis control](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=joint#film)** pauses during the second push. Tick 965 was the second of six extra camera exposures on that stroke. The [control log](../reference/carry/paired/high/full-016.json) records a predicted forward shortfall of 20.09 mm and a lateral error of 5.58 mm. The [compensator](CARRY_AXES.md) estimated that the added request would improve its objective by 1.55 mm. The arrow shows the request direction before rate limiting. The number beside it gives the incremental request magnitude. Actual object motion appears in the upper panels.

Both controllers ended push two about 13.43 mm from the goal. Both passed after a third push. The final error difference reflects the whole closed-loop trial. This clip alone cannot establish how much the highlighted correction helped.

**[East 008 · Occlusion](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=vision#film)** pauses at tick 956, the sixth of eleven extra exposures during push two. The target and one neighbor were hidden. The [tracker](CARRY_VISION.md) inferred up to 6.55 mm of XY motion since the last sighting. It estimated the hidden neighbor had moved 18.08 mm from reset. The [rotation memory](CARRY_SPIN.md) lowered the guard threshold to 15.62 mm on this push.

The [guard](../reference/carry/paired/east/full-008.json) latched at tick 956 and stayed active for the rest of the stroke. The simulator measured 19.24 mm of neighbor displacement at that instant. At tick 961, about 21 ms later, displacement first exceeded 20 mm. The guard limits additional forward requests while the nominal stroke continues. Both controllers finished within 10 mm of the goal and both failed the drift constraint.

## Read the paired recordings

Each pair shares the first probe. Push numbers include that probe. The two numeric columns show final target error and peak neighbor displacement in millimeters. A pass requires at most 10 mm of final error and at most 20 mm of displacement for each neighbor throughout the entire trial.

| Recording | V168 push · tick | V148 error / drift | V168 error / drift | Outcome |
|---|---:|---:|---:|---|
| [High 016 · compensation](../reference/carry/film-joint.mp4) | 2 · 965 | 3.84 / 8.54 | 2.11 / 8.59 | Both passed. |
| [East 008 · hidden poses](../reference/carry/film-vision.mp4) | 2 · 956 | 8.75 / 21.36 | 9.98 / 20.47 | Both exceeded the drift limit. |
| [Low 004 · gained pass](../reference/carry/film-gain.mp4) | 5 · 2834 | 10.26 / 18.02 | 9.58 / 18.16 | V168 moved inside the goal tolerance on push five. |
| [West 004 · lost pass](../reference/carry/film-loss.mp4) | 5 · 2831 | 7.74 / 16.93 | 32.35 / 19.02 | V168 ended with 29.46 mm of lateral error. |

The [selector](../tools/carry_video.py) prioritizes simultaneous forward and lateral requests for the first clip and a drift-guard trigger during occlusion for the second. The other two clips illustrate opposite pass outcomes. Across [all 108 layouts](../reference/carry/scores/summary.json), V168 passed 50 and V148 passed 53. Only V168 passed one layout and only V148 passed four.

## Camera sources and playback

[![Four Isaac Sim studio views of Franka on layout 000 in Low, High, West and East.](../reference/carry/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/carry.html?film=studio#film)

The [four-scene film](../reference/carry/film-studio.mp4) shows the first V168 trial in each scene at 15 fps. High and East passed. Low missed the goal by 0.36 mm beyond tolerance. West exceeded both limits. Low acquired 14 extra images and West acquired 10. High and East used the ordinary sampling schedule.

The comparison films run at 30 fps with a quarter-speed interval and a pause at the indicated tick. The clock reports simulation time at 240 Hz. The upper panels combine the latest camera image and a top view reconstructed from measured 3D poses. Black backgrounds isolate object pixels. The peak turn gives the largest rotation of any body so far in that push. The lower panel follows V168. Filled blue dots mark extra exposures and hollow dots mark scheduled ones. Shorter trials hold their final frame.

## Verify the recordings

From the repository root, use the [analysis environment](../CONTRIBUTING.md) and FFmpeg.

```powershell
python -B -m tools.carry_video reference/carry --select
python -B -m tools.carry_video reference/carry --verify
```

Verification rebuilds the selection and timelines from the paired JSON and NPZ files, checks the recording and website hashes, and decodes all 2,153 frames. To encode new footage, retain the studio JPEGs from [fresh trials](CARRY_CONTROL.md#collect-new-runs) and run `python -B -m tools.carry_video runs/new168 --out runs/new168-films`.
