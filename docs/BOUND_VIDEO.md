# V84 · How far can Franka push within the drift limit?

[Drift model](../bound_lab/backward.py) · [Spin correction](BOUND_WORLD.md) · [Selection and audit](../bound_render.py) · [Replay captions](../tools/bound_replay_video.py) · [Studio overlays](../tools/bound_video.py)

The yellow target has to finish within **10 mm** of the goal in XY. The red and green neighbors must remain within **20 mm** of their starting centers throughout each run. We measure displacement at every 240 Hz physics tick, starting before the probe. A later return to the starting position cannot undo a breach.

## The last push closes the gap in High 004

The rule below selected one of 10 gains and one of 20 losses in the [108-pair study](BOUND_RESULTS.md). Both examples used all five pushes on each side. Neither arm contacted a body during the opening descent in either example. The table lists final target error and peak neighbor displacement in millimeters.

| Layout | V46 error / drift | V84 error / drift | Files |
|---|---:|---:|---|
| High 004 · gain | 11.75 / 17.69 | **9.77 / 15.14** | [Film](../reference/bound/action-pair.mp4) · [Poster](../reference/bound/action-pair.png) · [Evidence](../reference/bound/action-pair.json) |
| Low 012 · loss | **5.79 / 17.58** | 46.64 / 17.93 | [Film](../reference/bound/regression-pair.mp4) · [Poster](../reference/bound/regression-pair.png) · [Evidence](../reference/bound/regression-pair.json) |

[High 004](../reference/bound/paired/high/full-004.json) starts with probe displacements of 61.77 mm for [V46](../reference/bound/paired/high/v46-004.json) and 61.75 mm for V84. After push four, V46 was closer to the goal at 17.87 mm against 23.31 mm. On the predicted fourth endpoint, 48 of 245 potential follow-ups survived. The estimated reach was 16.94 mm and the estimated finish error 9.25 mm. With the new RGB-D frame, the finish estimate dropped to 6.39 mm.

The final physics review kept two plans. Removing the travel score from both would have changed the chosen paddle start by 7.35 mm. With that score, the selected plan predicted 8.85 mm of final error. V84 stopped just inside tolerance while V46 finished 1.75 mm outside it. Only one of the two V84 candidates was executed.

### Low 012 · A warning comes too late

By push two, the [V84](../reference/bound/paired/low/full-012.json) target was closer than [V46](../reference/bound/paired/low/v46-012.json) to the goal, but its neighbors had already moved up to 15.25 mm. On push three V84 forecast only 10 surviving follow-ups. On push four that number fell to five. For the same predicted endpoint, the V77 range test estimated 6.22 mm of final error and the drift-aware test estimated 39.07 mm. The latter estimate was 39.05 mm when repeated with the next RGB-D observation.

All four feasible last-push plans forecast a miss. The chosen plan predicted 46.41 mm of final error. The actual distance changed from 46.66 to 46.64 mm. V84 preserved the drift budget, but the last action made almost no progress. V46 finished within both limits.

## Selection before viewing the paired outcomes

The selector scans all 108 paired layouts. One film shows a layout where only V84 passes, the other a layout where only V46 passes. For each direction, it applies the following rules in order.

1. Prefer trials with no paddle contact during probe descent for either controller. A contact occurs if any body receives more than 10⁻⁷ N·s in a descent tick.
2. Within each group, prefer both controllers using all five pushes, then V84 using a fourth push, then any remaining pair.
3. Within those priorities, prefer a V84 fourth or fifth command that changes when removing only the travel fee, world fee or guard fee. Each test subtracts one term at a time. All finalists, trajectories and feasibility flags stay fixed. This intervention cannot predict the actual outcome of another action.
4. Resolve ties by increasing case number, then Low, High, West and East.

These are outcome-selected illustrations. Four additional films show the first scheduled full-controller trial in each family, regardless of outcome. The baseline curve in those films comes from a separately executed V46 episode on the same layout.

## What the next push can do

On the third and fourth decisions, V84 forecasts the pose after executing its first command. From that pose it screens 245 potential follow-ups, combining seven directions, five offsets and seven drive requests. The drive lengths are 12, 25, 44, 70 and 112 mm plus two requests based on goal distance and estimated contact distance. The model checks geometry, start clearance, predicted drift and predicted breach risk. It keeps only starts with at least 6 mm of estimated clearance, predicted peak drift at most 20 mm and a predicted risk score at most 0.20.

* **Next reach** is the largest projected advance toward the goal among surviving commands, or zero when no command survives. The replay audit reconstructs the count using the stored scan and the same predicted pose and checks this maximum against the log.
* **Est. finish error** on the fourth decision takes the smallest remaining error over those discrete predicted endpoints and the unchanged center. There is no interpolation between tested distances. The third decision additionally discounts half of the estimated reach for another possible push. These estimates do not guarantee a feasible MPC stroke.
* **Target error** and **peak drift** use the actual trajectory. **Descent gap** and the opening probe margin use prior camera geometry. The contact impulse record tests whether the paddle actually touched another body.

## Reading the cameras

The two panels of each selected replay use the same simulation clock. White arrows represent nominal commands. A dashed arrow and the Before / Selected inset show a revised opening probe or a change from the cheapest feasible command by base cost to the full score winner. Several scoring terms can affect that inset. The caption can separately describe removing a single term. RGB-D feedback can adjust the stroke during contact.

Isaac Sim restores nine joint and finger coordinates and three body poses at each sampled tick. Each frame checks the tool center and transform readback. The timeline visits every eighth physics tick plus the exact endpoints. The shorter arm holds its final pose. The graphs include all physics ticks. Each of the final two V84 strokes pauses for 1.5 seconds, followed by a three-second hold on the result. The studio recordings instead use the live side camera at 15 fps and the latest overhead RGB observation. Their plots show V84 target motion in mint, the red neighbor in red and the green neighbor in blue.

## Original side-camera trials

These 1600 × 900 films show each first scheduled V84 run. Values in the table are target error / peak neighbor displacement in millimeters.

| Layout | V46 | V84 | Frames | Files |
|---|---:|---:|---:|---|
| Low 000 | **2.21 / 6.58** | 7.54 / 21.80 | 126 | [Film](../reference/bound/low-pair.mp4) · [Poster](../reference/bound/low-pair.png) |
| High 000 | 26.28 / 8.44 | 65.13 / 21.79 | 86 | [Film](../reference/bound/high-pair.mp4) · [Poster](../reference/bound/high-pair.png) |
| West 000 | **4.50 / 13.04** | **5.29 / 16.96** | 164 | [Film](../reference/bound/west-pair.mp4) · [Poster](../reference/bound/west-pair.png) |
| East 000 | 36.07 / 25.68 | 30.88 / 17.40 | 201 | [Film](../reference/bound/east-pair.mp4) · [Poster](../reference/bound/east-pair.png) |

[Low 000](../reference/bound/paired/low/full-000.json) reached the target area in two pushes and failed on neighbor drift. [High 000](../reference/bound/paired/high/full-000.json) crossed the drift threshold on the probe. [West 000](../reference/bound/paired/west/full-000.json) finished in three pushes with both constraints satisfied. In [East 000](../reference/bound/paired/east/full-000.json), V84 predicted no forward reach on the fourth endpoint. The subsequent search stopped without a verified continuation.

## Replay and encoding checks

| Film | Pause ticks | Poster tick / frame | Poses restored | Max tool error | Frames at 30 fps |
|---|---|---:|---:|---:|---:|
| High 004 | 2144 and 2768 | 2824 / 443 | 786 | 0.04507 mm | 573 · 19.10 s |
| Low 012 | 2152 and 2768 | 2824 / 443 | 787 | 0.04319 mm | 574 · 19.13 s |

Both 1920 × 1080 replays advanced zero physics ticks during rendering. The [renderer](../bound_render.py) checked the recorded geometry, source motion, command selection, clearance and drift forecasts before encoding. Source and final replay hashes match. The videos use H.264 with a 4:2:0 pixel format. All six files decoded completely. The two decoded replay poster frames differed from the PNGs by an average of 1.22 and 1.25 levels per channel on a 0–255 scale. The four studio posters correspond to frames 64, 24, 103 and 140 in table order above, each with less than 1.38 levels of average error. Indices start at zero.

## Reproduction

Use the [analysis environment](../requirements-world.txt), FFmpeg with libx264, Segoe UI plus Consolas or DejaVu fonts, and the [local Isaac Sim launcher](PANDA.md). Run from the repository root with unused working directories. Selection and encoding run in ordinary Python. Isaac Sim renders the recorded poses.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/bound'
$work = 'runs/v84-replay-new'
foreach ($direction in 'gain','loss') {
    python bound_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u bound_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Rendering failed for $direction" }
    python -m tools.bound_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original JPEG sequence is temporary. If retained, run `python -m tools.bound_video ROOT low` on a working copy containing the two trajectories, logs and corresponding `paired/low/frames/*.jpg`. The encoder declines to replace existing films or posters. The following commands capture fresh runs, which can produce different outcomes.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v84-studio-new'
$model = 'reference/bound/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u bound_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.bound_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
