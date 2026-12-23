# V76 · Can Franka make room for the next push?

[Evaluation](STAGE_RESULTS.md) · [Layout schedule](../stage_lab/robot.py) · [Selection and evidence](../stage_render.py) · [Comparison graphics](../tools/stage_replay_video.py) · [Side-camera graphics](../tools/stage_video.py)

Each controller has **five pushes**, including the probe. The yellow target must finish within **10 mm** of the goal in XY. The red and green neighbors must each stay within **20 mm** of their starting centers throughout the trial. Tables give final target error / largest neighbor displacement in millimeters.

## Two decisions to move the red neighbor

The [paired evaluation](STAGE_RESULTS.md) recorded 10 gains and 12 losses for V76 against V46. Both examples below met the highest selection priority. In each, removing only the staging cost would have switched the V76 command from a neighbor move to a target push. The comparison uses scores from the original search. Physical outcomes of the alternative commands remain unknown.

| Layout | V46 error / drift | V76 error / drift | Files |
|---|---:|---:|---|
| East 014 · gain | 8.85 / 20.14 | **8.00 / 13.05** | [Video](../reference/stage/action-pair.mp4) · [Poster](../reference/stage/action-pair.png) · [Evidence](../reference/stage/action-pair.json) |
| High 008 · loss | **8.53 / 18.37** | 14.93 / 16.47 | [Video](../reference/stage/regression-pair.mp4) · [Poster](../reference/stage/regression-pair.png) · [Evidence](../reference/stage/regression-pair.json) |

### East 014 · An early collision in a successful run

Both arms aimed at the red neighbor on push three. The staging cost moved [V76](../reference/stage/paired/east/full-014.json) from queue 4 to queue 3. The selected action moved the red center 11.38 mm between settled poses. The paddle first struck it **during descent**, at tick 1455. The sweep began at tick 1502, about 0.20 seconds later. Two descent ticks accounted for 2.262 of the 2.349 N·s of normal paddle impulse on red during that stroke. [V46](../reference/stage/paired/east/v46-014.json) registered zero descent impulse on the same push.

After push four the model predicted seven openings and the new RGB-D observation yielded just one. The fifth V76 action still reached the goal. V46 also reached the target tolerance but crossed the 20 mm neighbor limit at tick 2824. The V76 pass measures the two task criteria. The early contact remains a separate execution problem.

### High 008 · Plenty of openings with one push left

[V46](../reference/stage/paired/high/v46-008.json) moved red on push three, then took a detour. [V76](../reference/stage/paired/high/full-008.json) first pushed the target and moved red on push four. The staging cost changed the fourth selection from queue 1 to queue 2. Red moved 13.01 mm between settled poses, while target error rose from 29.56 to 31.89 mm.

All 35 target approaches passed the geometric screen both before and after the fourth push, matching the forecast. The two-push plan had predicted 10.35 mm of final error. After a fresh observation the closest of four feasible fifth-push forecasts was 13.59 mm away. The controller selected a push predicting 14.44 mm and finished at 14.93 mm. V46 entered the last push 14.35 mm from the goal and reduced the error to 8.53 mm.

Neither selected neighbor command exactly matched a newly generated neighbor proposal. The staging cost can also change the order of existing actions.

## How to read the two views

V46 and V76 ran on separate resets with matching nominal initial poses, goal, shape, friction and mass. Each panel follows the recorded state of its own run. White arrows indicate nominal paddle commands. The controller can adjust its motion with RGB-D feedback during execution. A dashed arrow and the command inset show the original probe if revised, or the cheapest feasible command by base cost when the full score selected another one.

**Can Franka reach the target next?** At the third and fourth decisions V76 evaluates [seven angles at five contact offsets](../stage_lab/backward.py) on the predicted state after one push. The opening count reports how many of those 35 target approaches pass the geometric check. The side-camera graphic fills one segment per accepted approach. The segments show the total, with no spatial meaning. A high count alone cannot guarantee a good final placement.

The evidence files compare this forecast (`lanes`) with the same screen applied to the settled RGB-D observations before and after the push (`lanes_before_rgbd` and `lanes_after_rgbd`). The replay verifies the initial scan against its hash. The [access audit](../stage_lab/score.py) uses the recovered geometry to regenerate proposals and check the opening count and staging cost of every finalist. The `move_selected` and `staging_selected` fields indicate an exact match of the commanded body and stroke to a regenerated proposal. The planner can also produce the same command through another route.

**Did the staging cost change the command?** For each decision the evidence file records the selected queue and the cheapest feasible queue after subtracting only the staging cost from each finalist. Both rankings retain all candidates, predicted poses and other costs. A change tests the effect on ranking. It cannot tell us how the alternative would have executed. The separate comparison with the cheapest command by base cost includes the effects of all scoring terms.

**Did the paddle actually move a neighbor?** A highlighted neighbor move requires a command aimed at that body, more than 10⁻⁷ N·s of direct normal paddle impulse on it and at least 1 mm of XY displacement between settled poses. These are film selection criteria. The benchmark still counts every physics tick for the 20 mm drift rule. A collision can move a neighbor even when Franka aims at the target.

### Selection policy

The [selector](../stage_render.py) examines 108 matched layouts. For each outcome direction it considers only pairs where exactly one controller passes. The following groups are in descending order of preference.

1. Either arm moves a neighbor on push three or four and both use all five pushes.
2. Either arm moves a neighbor on push three or four.
3. Either arm moves a neighbor before the fifth push.
4. Both arms use all five pushes.
5. V76 executes at least four pushes.
6. Any other pair with the required outcome.

Within each group the selector first prefers a V76 third or fourth command that changes when its staging cost is removed. It then takes the lowest case number, with ties resolved in Low, High, West, East order. The evidence files include the number of qualifying outcomes, the selection rule, the source hashes and the per-body contact measurements.

## Recorded-state replay checks

Isaac Sim restores the nine arm and finger joint coordinates and all three rigid body poses at each camera sample. The renderer verifies the readback, tool center and physics clock. Both views share a timeline sampled every eight 240 Hz ticks with exact final poses included. The shorter trace holds its final pose. Curves use all physics ticks. The films pause for 1.5 seconds at the third and fourth V76 pushes and hold the result for three seconds.

| Film | Pause ticks | Poster tick / frame | Rendered poses | Maximum tool error | Frames at 30 fps |
|---|---|---:|---:|---:|---:|
| East 014 | 1504 and 2120 | 2184 / 363 | 779 | 0.06188 mm | 570 · 19.00 s |
| High 008 | 1536 and 2152 | 2208 / 366 | 785 | 0.06069 mm | 573 · 19.10 s |

The two 1920 × 1080 H.264 replays decoded completely. The renderer checked 1,564 poses with zero additional physics ticks. SHA-256 checks covered each video, its poster, the initial scan and four trajectory and plan files per pair. The poster frames differed from the PNG files by 1.23 and 1.21 intensity levels per channel on average, on a 0–255 scale. Ticks and frames start at zero.

## Original side-camera recordings

Layout 000 in each family is recorded during evaluation regardless of outcome. The main view shows the V76 execution. The overhead inset displays the latest RGB image from the RGB-D stream. In the XY map, mint tracks the yellow target, red tracks the red neighbor and blue tracks the green neighbor. The V46 curve comes from its separate run on the same layout. A three-second result hold follows the last 15 fps camera sample.

| Layout | V46 error / drift | V76 error / drift | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | 60.47 / 21.09 | 11.45 / 19.52 | 242 | [Video](../reference/stage/low-pair.mp4) · [Poster](../reference/stage/low-pair.png) |
| High 000 | 13.90 / 17.64 | 31.91 / 18.17 | 201 | [Video](../reference/stage/high-pair.mp4) · [Poster](../reference/stage/high-pair.png) |
| West 000 | **9.59 / 16.55** | **2.33 / 11.60** | 242 | [Video](../reference/stage/west-pair.mp4) · [Poster](../reference/stage/west-pair.png) |
| East 000 | 24.34 / 17.20 | 33.52 / 39.31 | 203 | [Video](../reference/stage/east-pair.mp4) · [Poster](../reference/stage/east-pair.png) |

[Low 000](../reference/stage/paired/low/full-000.json) finishes 1.45 mm outside the goal after five pushes. [High 000](../reference/stage/paired/high/full-000.json) illustrates the gap between geometric access and control. The fourth push left 28 clear approaches on the RGB-D screen, close to the forecast of 30. The planner could verify no fifth trajectory within the drift limit, so it stopped.

[West 000](../reference/stage/paired/west/full-000.json) reached 10.57 mm of error on push four and 2.33 mm on push five. [East 000](../reference/stage/paired/east/full-000.json) selected a command matching a newly proposed neighbor move on push three, shifting red by 13.78 mm between settled poses. During the next push the paddle touched only the target. The [contact trace](../reference/stage/paired/east/full-000.npz) records 0.228 N·s of normal impulse between the target and red. Red crossed its drift limit at tick 2207 and peak drift reached 39.31 mm. The controller stopped after that fourth push.

All four 1600 × 900 H.264 streams decoded completely. Their frame counts equal the number of camera samples plus the 45-frame final hold. The Low, High, West and East posters correspond to frames 142, 140, 142 and 141 respectively. Each decoded frame differed from its PNG by at most 1.40 intensity levels per channel on average.

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264, Segoe UI plus Consolas or DejaVu fonts, and the [local Isaac Sim launcher](PANDA.md). Run from the repository root with unused working directories. Selection and encoding run in ordinary Python. Isaac Sim renders the recorded poses.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/stage'
$work = 'runs/v76-replay-new'
foreach ($direction in 'gain','loss') {
    python stage_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u stage_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.stage_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original JPEG sequence is temporary. If retained, run `python -m tools.stage_video ROOT low` on a working copy containing the two trajectories, logs and corresponding `paired/low/frames/*.jpg`. The encoder declines to replace existing films or posters. The following commands capture fresh runs, which can produce different outcomes.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v76-studio-new'
$model = 'reference/stage/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u stage_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.stage_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
