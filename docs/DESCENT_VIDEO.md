# V128 · Will the paddle clear the neighbors?

[All 108 layouts](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html) · [Results](DESCENT_RESULTS.md) · [Controller](DESCENT_CONTROL.md) · [Tilt predictions](DESCENT_WORLD.md) · [Selection code](../descent_render.py)

The yellow target must finish within **10 mm** of the goal center. Neither the red nor the green neighbor can move more than **20 mm** from its initial position at any point, including descent and lift. Franka has five pushes, including the initial probe. The drift plot keeps the worst displacement so far, even if a neighbor later returns.

## How to read the comparisons

The left panel shows V124 and the right panel shows V128. Both start with the same object poses, materials and goal. Each then follows its own observations. A shared simulation clock keeps the views synchronized. An arm that finishes early stays at its last recorded pose.

- **Before descending**, the card shows the smallest predicted gap along the approach and the largest predicted probability that any single body reaches 45° of tilt. These estimates concern the highlighted command. The caption can also show the highest risk among alternatives.
- **During descent**, the inset shows the RGB image from the actual RGB-D check and the number of poses recovered. The card identifies the object closest to its clearance limit, after accounting for the stricter requirement on an obscured pose.
- **On the map**, the solid arrow shows the current proposal. A dashed arrow shows the previous preferred proposal when the approach review changes the contact. A proposed action can still be withdrawn. A new push counts when the paddle starts its forward stroke.

## Three recordings from the paired test

| Layout | V124 error / peak drift | V128 error / peak drift | Focus | Files |
|---|---:|---:|---|---|
| West 018 | 23.16 / 29.86 mm | **7.65 / 9.23 mm** | Push 2 | [Film](../reference/descent/action-pair.mp4) · [Measurements](../reference/descent/action-pair.json) |
| High 024 | **9.59 / 16.71 mm** | 15.06 / 17.66 mm | Push 5 | [Film](../reference/descent/regression-pair.mp4) · [Measurements](../reference/descent/regression-pair.json) |
| East 010 | 15.58 / 16.12 mm | 26.93 / 16.27 mm | Push 4 | [Film](../reference/descent/retry-pair.mp4) · [Measurements](../reference/descent/retry-pair.json) |

The selector chose one of the **three** V128-only passes and one of the **16** V124-only passes. Within each group it prefers a change in the first command of the planned sequence, then a veto of the previously preferred queue, then a larger shift between corresponding start or end points. The third film comes from the remaining 106 layouts. It prioritizes withdrawal with replacement, then any withdrawal, then the largest single-body probability of 45° tilt across the reviewed queues. Ties follow case number and family. Each film illustrates one decision. See the [paired study](DESCENT_RESULTS.md) for the full comparison.

### West 018 · A different angle on the red neighbor

[![The paddle approaches the red neighbor from two directions in West 018](../reference/descent/action-pair.png)](../reference/descent/action-pair.mp4)

Two of the four queues for push two start with the same risky contact. The smallest predicted gap is **0.86 mm** and the estimated risk of 45° tilt is **40.04%**. Both the 1.2 mm clearance check and the 35% tilt check reject those queues. V128 still aims for red, shifting a paddle endpoint by **52.29 mm**. At tick 841 the camera cannot recover any pose. The smallest estimated gap of 6.68 mm clears the 4 mm requirement for an unobserved body.

After this push, V128 has used 8.93 mm of its drift allowance and V124 has used 13.99 mm. On push four V124 crosses the 20 mm limit at tick 2,205. V128 finishes inside both limits. This comparison does not isolate the effect of the tilt check because clearance alone would also have rejected the original choice.

### High 024 · More clearance, little progress

[![V124 finishes while V128 prepares one more push in High 024](../reference/descent/regression-pair.png)](../reference/descent/regression-pair.mp4)

V124 reaches the goal in four pushes. V128 still has 15.51 mm left. On its fifth and final attempt V128 moves the start of the planned stroke by **3.50 mm**. The predicted gap to the green neighbor increases from 2.31 to 5.70 mm. Removing the sweep term and its veto in the same shortlist would restore the earlier choice. The revised contact passes the visual check, yet the target error falls by just **0.45 mm**.

### East 010 · The camera rejects the second choice

[![Franka withdraws after an occluded camera observation in East 010](../reference/descent/retry-pair.png)](../reference/descent/retry-pair.mp4)

Three different decisions occur before the fourth push.

1. The controller rejects its preferred contact with red after predicting a **67.97%** chance of reaching 45° of tilt. The proposal clears the geometric screen. Removing the tilt term and its veto would restore that choice.
2. Franka approaches a different part of red. At tick **2,094** the camera recovers no complete pose. The estimated gap of **2.08 mm** would clear the 2 mm limit for a visible body. It falls short of the 4 mm required here. Franka lifts and returns to park.
3. At tick **2,522**, a new check accepts a replacement aimed at yellow. The fourth push increases the target error from 24.71 to 27.36 mm. Both controllers stay within the drift limit and miss the goal.

### Low 021 · A successful withdrawal during the same study

The [third push in Low 021](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=low-21&push=3#vision) begins with 46.00 mm left to the goal. At tick **1,481** the camera recovers none of the three poses. The last available geometry gives green only **1.89 mm** of clearance against a **4 mm** requirement. At tick **1,909** a new exposure recovers the green pose. Its estimated clearance is now **14.81 mm** against a **2 mm** requirement. The replacement becomes the third and final push. V128 ends 8.96 mm from the goal with 12.03 mm of peak drift. Both controllers pass. [Recorded decisions](../reference/descent/paired/low/full-021.json)

The independent study contains four withdrawals followed by replacements. Three of those V128 trials pass. The outcomes of the withdrawn proposals remain unknown.

### Separate withdrawal test

The [Low 016 film](../reference/descent/retreat-pair.mp4) deliberately revisits a close approach from an earlier experiment. Its [protocol](DESCENT_CONTROL.md#withdrawal-test) and [measurements](../reference/descent/example/audit.json) are separate from the 108 paired layouts.

## First trial in every family

| Family | V124 error / peak drift | V128 error / peak drift | Studio film |
|---|---:|---:|---|
| Low | 1.60 / 11.30 mm | 4.46 / 8.40 mm | [Low 000](../reference/descent/low-pair.mp4) |
| High | 2.58 / 5.25 mm | 3.55 / 5.72 mm | [High 000](../reference/descent/high-pair.mp4) |
| West | 7.95 / 18.36 mm | 8.16 / 17.67 mm | [West 000](../reference/descent/west-pair.mp4) |
| East | 6.18 / 19.61 mm | 8.30 / 13.71 mm | [East 000](../reference/descent/east-pair.mp4) |

The four studio films show case 000 in each family regardless of outcome. All eight runs pass. Their side views were captured during V128 execution. Each pairs the current proposal and latest available RGB image with traces from the two trials. The combined view uses 1600 × 900 pixels at 15 fps. The final panel holds for three seconds and reports measurements from all 240 Hz states, including any withdrawals.

## Where the frames come from

The [renderer](../descent_render.py) imports the recorded joint angles and rigid transforms into the corresponding Isaac Sim scene. It re-renders both arms with **zero physics steps** after initialization. At every sample it verifies the restored poses, joints and tool position. The camera inset comes directly from the original trial. The plots use the 240 Hz trajectory, including any movement after a canceled descent.

The [encoder](../tools/descent_replay_video.py) uses 1920 × 1080 pixels at 30 fps. It normally shows every eighth physics state. From 40 ticks before to 88 ticks after the highlighted camera check it shows every second state at one-quarter speed. It adds two seconds at the check, one second at the next check or 78 ticks later, and three seconds at the end. Rendered images are temporary. Encoding verifies the camera sequence hashes before writing the films. The public verification command below checks selection against the recordings, sample times, recorded tool agreement, frame counts and hashes of the distributed posters and films.

| Isaac Sim 6.2.0-rc.14 | V124 frames | V128 frames | Largest tool disagreement | Pause ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| West 018 | 365 | 366 | 0.06060 mm | 841 and 919 | 546 |
| High 024 | 316 | 440 | 0.04694 mm | 2,712 and 2,790 | 620 |
| East 010 | 443 | 496 | 0.06151 mm | 2,094 and 2,522 | 676 |

## Reproduce the films

Run from the repository root with NumPy, Pillow and the [project dependencies](../CONTRIBUTING.md). The [tests](../tests/test_descent_video.py), selection and public verification run on the CPU.

```powershell
$root = 'reference/descent'
python -B -m unittest discover -s tests -p 'test_descent_video.py'
python -B -m tools.descent_replay_video $root --verify
python -B descent_render.py $root --direction gain --select
```

Use the local Isaac Sim launcher, FFmpeg with libx264 and a fresh directory to render and encode. The overlays use Segoe UI and Consolas or DejaVu fonts. A different rendering environment can change pixels and file hashes.

```powershell
$root = 'reference/descent'
$work = 'runs/v128-comparisons'
$sim = 'C:/omninverse/python.bat'
foreach ($direction in 'gain','loss','retry') {
    & $sim -B -u descent_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -B -m tools.descent_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
python -B -m tools.descent_replay_video $root --out "$work/video" --verify
```

The original studio JPEGs are temporary. To [record and encode](../tools/descent_video.py) the first trial again, use a fresh output directory. A new simulation can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v128-studio'
$model = 'reference/rescue/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u descent_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -B -m tools.descent_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
