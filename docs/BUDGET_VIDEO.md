# V60 · Two ways the last push can end

[Benchmark](BUDGET_RESULTS.md) · [Replay renderer](../budget_render.py) · [Comparison encoder](../tools/budget_replay_video.py) · [Original camera encoder](../tools/budget_video.py)

The yellow target must finish within **10 mm** of the goal. Both neighbors must stay within **20 mm** of their own starting centers at every 240 Hz physics tick. The first probe counts toward the five-push limit. Each row below gives the final target XY error followed by the largest neighbor displacement, both in millimeters.

## Two measured comparisons

| Layout | V46 error / drift | V60 error / drift | Files |
|---|---:|---:|---|
| West 018 · gained | 96.45 / <0.01 | **0.90 / 16.25** | [Video](../reference/budget/action-pair.mp4) · [Poster](../reference/budget/action-pair.png) · [Record](../reference/budget/action-pair.json) |
| High 007 · lost | **3.58 / 15.47** | 12.77 / 17.67 | [Video](../reference/budget/regression-pair.mp4) · [Poster](../reference/budget/regression-pair.png) · [Record](../reference/budget/regression-pair.json) |

**West 018.** After the probe, all seven reviewed V46 trajectories failed its drift check. The [baseline](../reference/budget/paired/west/v46-018.json) stopped at tick 641. The [V60 run](../reference/budget/paired/west/full-018.json) pushed the target, moved the red neighbor on push 3 and got within 10.63 mm on push 4. Reranking shifted the proposed start of the last push by 41.6 mm and changed the endpoint. V60 finished 0.90 mm from the goal. The left panel holds the last measured V46 pose after the early stop. The gap between the controllers opened before the final reranking.

**High 007.** The [baseline](../reference/budget/paired/high/v46-007.json) moved a neighbor on push 4 and finished with a target push. [V60](../reference/budget/paired/high/full-007.json) switched its proposed fourth push from a neighbor to the target. The error fell to 12.77 mm. For push 5, reranking moved the starting point 10.0 mm and kept the same endpoint. The [measured record](../reference/budget/paired/high/full-007.npz) contains zero hand impulse on all three bodies over that stroke, ticks 2514 through 3131. The final error stayed at 12.77 mm. A nominal command can pass the model's checks and still fail to make contact.

## How to read the replay

The left and right views show independent trials with the same scheduled starting layout, material parameters and goal. The two progress bars count pushes begun. The overhead plots use the three recorded rigid transforms, the new [V60 footprints](../budget_lab/robot.py) and the target's measured center path. The rings mark the goal tolerance and both neighbor limits. White arrows show nominal strokes. A dashed arrow and the “Before” inset show the first command of the cheapest feasible V60 queue before final reranking. “Selected” shows the command sent to the visual servo. The original proposal is separate from V46's action. Servo corrections can change the actual motion.

The selector reads all 108 paired outcomes. Within each direction, it prioritizes a changed first command at push 4 or 5, then a changed command at any push, then any case with the desired outcome. It orders each group by increasing layout number and then Low, High, West and East. Both selected cases qualify in the first group. It verifies changes from feasible queue costs, logged actions and `learning.before`. A queue change with the same first command does not count.

**Two limits on interpretation.** Selection deliberately favors a gain and a loss with a late command change. Only the complete paired study measures how often either occurs. Also, the controllers can generate different candidate sets, receive different observations and follow different contact histories. V60 combines learned response, action value and policy terms with explicit budget and underpush costs. These examples cannot identify the effect of a single term or establish how the unexecuted proposal would have turned out.

### Rendering checks

Both comparison films are labeled **recorded-state replay**. Isaac Sim sets the nine logged Panda joint positions and all three body transforms for each sample, then renders without advancing physics. The renderer checks joint and body readback, tool position and the physics clock. The panels use a shared 240 Hz clock sampled every eight ticks, including each exact endpoint. Error and peak-drift curves include intervening ticks. Both views pause together for 1.5 seconds at the illustrated decisions and hold the final result for three seconds.

| Film | Pause ticks | Poster tick / video frame | Maximum tool error | Frames at 30 fps |
|---|---|---:|---:|---:|
| West 018 | 2776 | 2832 / 399 | 0.060 mm | 528 · 17.60 s |
| High 007 | 2152 and 2768 | 2824 / 443 | 0.062 mm | 573 · 19.10 s |

Both replays together rendered 1,261 recorded arm poses with zero additional physics steps. Both 1920 × 1080 H.264 streams decoded through their final frames. Frame indices start at zero. The decoded poster frames differed from their PNG counterparts by less than 1.25 intensity levels on average per RGB channel. The small overhead diagrams use a fixed window and can crop the edge of an outer tile. The measurements use the complete recorded states.

## Original side-camera films

The first recording in each family was captured during execution regardless of outcome. The large view follows V60 at 15 fps. The overhead panel holds the most recent measured RGB image from the RGB-D sensor. V46's error curve comes from its own measured run. The displayed return and shortfall cost come from the model. Each 1600 × 900 film ends with a three-second summary. Decoded frame counts agree with the archived studio timestamps plus that 45-frame hold.

| Layout | V46 error / drift | V60 error / drift | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | **9.15 / 16.47** | 11.22 / 17.24 | 242 | [Video](../reference/budget/low-pair.mp4) · [Poster](../reference/budget/low-pair.png) |
| High 000 | **7.62 / 17.06** | **6.49 / 15.42** | 202 | [Video](../reference/budget/high-pair.mp4) · [Poster](../reference/budget/high-pair.png) |
| West 000 | 14.98 / 16.70 | 25.57 / 16.35 | 163 | [Video](../reference/budget/west-pair.mp4) · [Poster](../reference/budget/west-pair.png) |
| East 000 | **3.18 / 12.42** | **4.10 / 11.75** | 124 | [Video](../reference/budget/east-pair.mp4) · [Poster](../reference/budget/east-pair.png) |

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264 and either Segoe UI plus Consolas or the DejaVu fonts. Set the simulator launcher to the [local Isaac Sim installation](PANDA.md). Run from the repository root.

### Paired replays

Selection runs in ordinary Python. The render step needs Isaac Sim. The last command produces the MP4, poster and JSON in a fresh directory. The JSON includes source SHA-256 hashes, geometry, selected commands, hand impulses, camera-stream hashes, tool checks and output hashes. Different renderers and encoders can produce different pixels.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/budget'
$work = 'runs/v60-replay-new'
foreach ($direction in 'gain','loss') {
    python budget_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u budget_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.budget_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

### Original camera films

The studio encoder needs the original `paired/<family>/frames/*.jpg` sequence and the corresponding two trial logs. It writes directly into its input root and replaces same-named studio films there. Use a separate working copy with those frames for these commands.

```powershell
python -m tools.budget_video reference/budget low
python -m tools.budget_video reference/budget high
python -m tools.budget_video reference/budget west
python -m tools.budget_video reference/budget east
```

The archive retains the films, sensor arrays and trajectories. The side-camera JPEGs are temporary. Without these frames, use a fresh working directory and collect one pair in each family. This reruns the controllers and the physics simulation, so measured outcomes can vary.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v60-studio-new'
$model = 'reference/budget/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u budget_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.budget_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
