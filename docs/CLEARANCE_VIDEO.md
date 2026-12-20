# V64 · One placement gained and one lost

[Benchmark](CLEARANCE_RESULTS.md) · [Replay selection](../clearance_render.py) · [Replay overlays](../tools/clearance_replay_video.py) · [Camera film encoder](../tools/clearance_video.py)

A joint pass requires the yellow target to finish within **10 mm** of the goal. Each neighbor must stay within **20 mm** of its own starting center throughout the entire trial. The five pushes include the probe. Each table reports final target error / largest neighbor displacement, in millimeters.

## Two outcomes from the same benchmark

| Layout | V46 error / drift | V64 error / drift | Files |
|---|---:|---:|---|
| West 013 · gained | 63.88 / 6.13 | **5.34 / 16.71** | [Video](../reference/clearance/action-pair.mp4) · [Poster](../reference/clearance/action-pair.png) · [Record](../reference/clearance/action-pair.json) |
| East 002 · lost | **4.66 / 8.80** | 19.78 / 18.29 | [Video](../reference/clearance/regression-pair.mp4) · [Poster](../reference/clearance/regression-pair.png) · [Record](../reference/clearance/regression-pair.json) |

**West 013.** The [V64 controller](../reference/clearance/paired/west/full-013.json) backs up 2 mm and shortens the endpoint by 6 mm. The estimated descent gap rises from 7.22 to 9.20 mm. Neither robot touches an object on descent. After two strokes, [V46](../reference/clearance/paired/west/v46-013.json) finds no verified plan within its predicted drift limit and stops. Its panel holds the final measured pose. V64 takes two more strokes, testing nine additional approaches for push four and reducing the target error from 34.64 to 5.34 mm.

**East 002.** The [V46 paddle](../reference/clearance/paired/east/v46-002.json) makes contact during descent at tick 214. Its first stroke accumulates 130.17 N·s of normal impulse magnitude on the target and moves it just 0.24 mm. The [V64 probe](../reference/clearance/paired/east/full-002.json) starts 8 mm farther back, clears the descent and moves the target 56.64 mm with 0.41 N·s. V64 then pushes a neighbor on stroke three. The last two target pushes reduce the error from 35.28 to 22.12 and then 19.78 mm. V46 recovers on its last push and passes. These traces show why [probe contact](CLEARANCE_PROBE.md) and task success need separate measurements.

## Reading the comparisons

The [selector](../clearance_render.py) searches all 108 matched layouts. For a gain it prioritizes a revised probe where V46 touched an object during descent and V64 avoided early descent contact. Its next choices are any gain with a revised probe and then any gain. For a loss it prioritizes trials where both controllers were outside the goal and inside the drift limit after push three and both continued. Its next choices are a loss with a fourth V64 push and then any loss. Each priority group is sorted by case number, then Low, High, West and East.

There were nine gains and nine losses. No gain combined a revised probe with an avoided V46 descent contact. West 013 qualifies in the second gain group and East 002 in the first loss group.

The two panels follow separate runs from the same scheduled layout, goal and material parameters. Bars count the pushes begun. The overhead diagrams use the recorded body transforms and a common window fitted to both trials. Rings mark goal and neighbor limits. White arrows show nominal commands. A dashed arrow and the Before inset show a proposal that V64 changed. For the probe, that proposal is the initial information-seeking action. Later it is the first command of the cheapest feasible queue before final reranking. The Selected inset shows the nominal command issued. Further RGB-D servo corrections can alter execution.

**The selected clips illustrate individual outcomes.** They cannot estimate their frequency or the effect of a single planner term. The controllers can receive different visual observations, generate different candidate sets and experience different contact histories. The [eight-case intervention](CLEARANCE_STRESS.md) tests the probe separately.

### Rendering checks

The side-by-side films are labeled **recorded-state replay**. Isaac Sim reads each of the nine logged Panda joint positions and all three object transforms for each rendered sample and checks the resulting poses and tool center. The views share one clock sampled every eight physics ticks at 240 Hz. Each includes its exact endpoint and holds there while the other arm completes its trial. Curves include intervening physics ticks. The comparison pauses for 1.5 seconds at each selected decision and holds the final result for three seconds.

| Film | Pause ticks | Poster tick / frame | Rendered poses | Maximum tool center error | Frames at 30 fps |
|---|---|---:|---:|---:|---:|
| West 013 | 256 and 2152 | 2216 / 367 | 476 | 0.043 mm | 497 · 16.57 s |
| East 002 | 2160 and 2776 | 2832 / 444 | 788 | 0.062 mm | 574 · 19.13 s |

The two replays rendered 1,264 measured arm poses with zero additional physics steps. Both 1920 × 1080 H.264 streams decoded in full. The mean absolute difference between each decoded poster frame and its PNG was below 1.24 intensity levels per RGB channel. Frame and tick numbers start at zero.

## Original side-camera films

The first layout in each family was recorded during simulation regardless of the outcome. Both controllers passed on all four layouts. The side camera follows V64, the overhead inset holds the most recent measured RGB image and the V46 curve uses its separate trial. The approach gap and terminal success estimate are model outputs. Each 1600 × 900 H.264 stream decoded to its last frame at 15 fps. Frame counts match the archived studio clock plus the 45-frame summary.

| Layout | V46 error / drift | V64 error / drift | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | 8.20 / 17.05 | 7.96 / 16.76 | 164 | [Video](../reference/clearance/low-pair.mp4) · [Poster](../reference/clearance/low-pair.png) |
| High 000 | 4.55 / 10.82 | 4.36 / 6.60 | 163 | [Video](../reference/clearance/high-pair.mp4) · [Poster](../reference/clearance/high-pair.png) |
| West 000 | 7.09 / 11.63 | 1.97 / 13.18 | 164 | [Video](../reference/clearance/west-pair.mp4) · [Poster](../reference/clearance/west-pair.png) |
| East 000 | 6.59 / 14.93 | 6.44 / 15.14 | 164 | [Video](../reference/clearance/east-pair.mp4) · [Poster](../reference/clearance/east-pair.png) |

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264 and either Segoe UI plus Consolas or the DejaVu fonts. Adjust the [Isaac Sim launcher](PANDA.md) for the local installation. Run these commands from the repository root with a fresh working directory.

### Paired replays

Selection uses ordinary Python and reads the measured state archives. Rendering needs Isaac Sim. Encoding checks the input recordings, captured camera hashes and joint readbacks before writing the MP4, poster and JSON record. Different renderers and encoders can produce different pixels.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/clearance'
$work = 'runs/v64-replay-new'
foreach ($direction in 'gain','loss') {
    python clearance_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u clearance_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.clearance_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

### Original camera films

The original JPEGs are temporary. If retained, use `python -m tools.clearance_video ROOT low` in a working copy that contains both logs and the corresponding `paired/low/frames/*.jpg`. The camera encoder writes directly into ROOT. The following commands collect fresh first pairs and encode the new footage. Rerunning the simulation can yield different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v64-studio-new'
$model = 'reference/clearance/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u clearance_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.clearance_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
