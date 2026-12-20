# V72 · What changed after the world model updated its forecast?

[Fourth-push interventions](CYCLE_BRANCH.md) · [Candidate generation](../cycle_lab/library.py) · [First-pass ranking](../cycle_lab/search.py) · [Replay selection](../cycle_render.py) · [Comparison graphics](../tools/cycle_replay_video.py) · [Studio graphics](../tools/cycle_video.py)

The target must finish within **10 mm** of its goal in XY. Neither neighbor may move more than **20 mm** from its own reset center at any physics tick. The five pushes include the initial probe. Results below give final target error / largest neighbor displacement in millimeters.

## Watch the third push

In both examples the controller that eventually succeeded used push three to move the red neighbor. The two layouts share an object family and differ in their initial poses and goals. The [full benchmark](CYCLE_RESULTS.md) recorded nine V72 gains and 20 losses against V46. These two selected cases cannot establish how often a detour helps.

| Layout | V46 error / drift | V72 error / drift | Files |
|---|---:|---:|---|
| West 014 · gain | 16.28 / 9.12 | **9.64 / 17.17** | [Video](../reference/cycle/action-pair.mp4) · [Poster](../reference/cycle/action-pair.png) · [Evidence](../reference/cycle/action-pair.json) |
| West 000 · loss | **5.52 / 13.67** | 20.68 / 15.94 | [Video](../reference/cycle/regression-pair.mp4) · [Poster](../reference/cycle/regression-pair.png) · [Evidence](../reference/cycle/regression-pair.json) |

**West 014.** On push three [V72](../reference/cycle/paired/west/full-014.json) delivered 0.0704 N·s of normal impulse to the red neighbor. Its center moved 9.73 mm between settled states. The target moved less than 0.001 mm, leaving 50.20 mm to go. Peak neighbor drift reached 11.97 mm. [V46](../reference/cycle/paired/west/v46-014.json) pushed the yellow target and had 53.34 mm left.

V72 added eight proposals on push four. Its GPU screen kept 23 of 48 candidates. After that push V72 had 15.50 mm left and V46 had 46.00 mm left. On push five V72 added eight proposals again and kept 33 of 90 candidates. The world model revised the selected action’s predicted error from 9.36 to 8.99 mm. The measured error was 9.64 mm, inside the goal by 0.36 mm.

**West 000.** [V46](../reference/cycle/paired/west/v46-000.json) moved the red neighbor 7.06 mm on push three. [V72](../reference/cycle/paired/west/full-000.json) applied paddle contact only to the target during this push and finished it closer to the goal, 35.83 mm versus 44.99 mm. The next push reversed the lead. V46 took a detour and reached 15.75 mm while V72 still had 24.79 mm to go.

On push five V72 added eight proposals and kept 33 of 82 candidates. Even the closest forecast among the three feasible finalists was 19.52 mm from the goal. The selected action’s forecast changed from 20.92 to 19.52 mm, and the target finished 20.68 mm away. V46 reached 5.52 mm. The West side-camera film below shows this same V72 execution from a second viewpoint.

## How to read the paired replays

Each side follows a different execution of the same scheduled layout, object properties and goal. White arrows show the nominal commands sent to the robot. A dashed arrow marks a proposal revised before execution. For the probe it marks the original information-seeking action. Later it marks the first command in the cheapest feasible queue by base cost. The Before and Selected inset compares these proposals. RGB-D feedback can adjust the nominal command again during execution.

The [selector](../cycle_render.py) checks all 108 paired layouts. For each outcome direction it first looks for pairs in which both controllers remained outside the goal but inside the drift limit after push three and both used push five. Within that group it prefers layouts with generated proposals on push four or five where removal of the explicit world-model cost also changes a late command. The next choices are a pair with late generated proposals, then any other pair in that group. Next come cases with a fourth V72 push, then any case with that outcome. Within a priority group, lower case numbers come first, followed by Low, High, West and East.

Both examples came from the second priority group. In West 000, applying the full score to the fifth-push candidates changed the choice from queue 0 to queue 2, moving the starting point by 21.89 mm. Removing only the explicit world-model cost still selected queue 2. This single-term check left the selected command unchanged at every post-probe decision in both examples. Neither film isolates a benefit from the extra cost term.

Three quantities distinguish planning from execution.

* **Generated proposals** count geometrically accepted additions to the first candidate layer. The screening count includes both original and added candidates. The kept count gives the number sent onward to the solver. These counts do not identify whether the executed command came from an added proposal.
* **Forecast correction** compares the predicted target center before and after the world model updates a selected action. The reported millimeter errors are distances to the goal. The trace and result use the measured target pose.
* **Ranking change** compares the selected command against the lowest-cost feasible command after removing only the explicit world-model cost. This keeps the corrected trajectories, other scores and candidate pool fixed. It cannot predict how another command would have executed. The [V71 branch study](CYCLE_BRANCH.md) separately tested alternate actions on historical failures.

## Rendering checks

Both comparisons are labeled **recorded-state replay**. Isaac Sim places the arm using nine recorded joint positions and the objects using their measured transforms. It checks joint and rigid-body readback, tool center and the physics clock. The panels share a timeline sampled every eight ticks at 240 Hz, including both exact endpoints. The shorter recording holds its final pose. The curves include every physics tick. The last two V72 commands pause for 1.5 seconds each and the film holds the final result for three seconds.

| Film | Pause ticks | Poster tick / frame | Rendered poses | Maximum tool error | Frames at 30 fps |
|---|---|---:|---:|---:|---:|
| West 014 | 2120 and 2744 | 2808 / 441 | 780 | 0.04437 mm | 570 · 19.00 s |
| West 000 | 2152 and 2776 | 2832 / 444 | 788 | 0.06048 mm | 574 · 19.13 s |

Isaac Sim checked 1,568 poses with zero additional physics steps. Both 1920 × 1080 H.264 films decoded fully. File hashes matched the video, poster and four original source files in each evidence record. The mean absolute difference between the decoded poster frame and its PNG was 1.24 intensity levels per channel for West 014 and 1.26 for West 000 on a 0–255 scale. Tick and frame numbers start at zero.

## Original side-camera films

The first layout in each family is recorded during execution regardless of outcome. V72 appears in the main camera. The inset holds the latest acquired overhead RGB image. The V46 curve comes from a separate run. Each film adds a three-second result hold to its 15 fps camera stream.

| Layout | V46 error / drift | V72 error / drift | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | 19.06 / 16.53 | 24.76 / 20.64 | 201 | [Video](../reference/cycle/low-pair.mp4) · [Poster](../reference/cycle/low-pair.png) |
| High 000 | **3.81 / 6.48** | **4.06 / 5.90** | 125 | [Video](../reference/cycle/high-pair.mp4) · [Poster](../reference/cycle/high-pair.png) |
| West 000 | **5.52 / 13.67** | 20.68 / 15.94 | 242 | [Video](../reference/cycle/west-pair.mp4) · [Poster](../reference/cycle/west-pair.png) |
| East 000 | **8.74 / 15.66** | 13.18 / 16.70 | 242 | [Video](../reference/cycle/east-pair.mp4) · [Poster](../reference/cycle/east-pair.png) |

[Low 000](../reference/cycle/paired/low/full-000.json) stops after push four when a neighbor exceeds the drift limit. [High 000](../reference/cycle/paired/high/full-000.json) reaches the goal in two pushes. West and East use all five. Each adds eight proposals on its fifth push. The first-pass screen keeps 33 of 82 candidates in West and 33 of 90 in East. Neither V72 attempt reaches the goal. All four 1600 × 900 H.264 streams decoded fully and their frame counts match the studio timestamps plus the final 45 frames.

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264, Segoe UI plus Consolas or DejaVu fonts, and the [local Isaac Sim launcher](PANDA.md). Run from the repository root with unused working directories. Selection and encoding run in ordinary Python. Isaac Sim renders the recorded poses.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/cycle'
$work = 'runs/v72-replay-new'
foreach ($direction in 'gain','loss') {
    python cycle_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u cycle_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.cycle_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original JPEG sequence is temporary. If retained, run `python -m tools.cycle_video ROOT low` on a working copy containing the two trajectories, logs and corresponding `paired/low/frames/*.jpg`. The encoder declines to replace existing films or posters. The following commands capture fresh runs, which can produce different outcomes.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v72-studio-new'
$model = 'reference/cycle/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u cycle_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.cycle_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
