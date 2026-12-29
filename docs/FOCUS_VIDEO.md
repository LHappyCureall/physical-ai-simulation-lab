# V132 · Franka after the first push

[Watch all seven films](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#film) · [Results](FOCUS_RESULTS.md) · [Reproduce the trial](FOCUS_CONTROL.md)

## Three synchronized comparisons

Each comparison starts with the same measured 240 Hz probe. V128 runs on the left and V132 on the right. The yellow object must finish within 10 mm of the goal. Red and green must stay within 20 mm of their starting centers throughout. A line crossing the drift threshold marks a failure even if the neighbor later returns. When one controller stops, its panel holds the last measured state while the other continues.

| Example | Layout | Push | V128 error / drift | V132 error / drift |
|---|---|---:|---:|---:|
| [V132 pass](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=action#film) · [MP4](../reference/focus/action-pair.mp4) · [Audit](../reference/focus/action-pair.json) | East 021 | 5 | 13.46 / 16.41 mm | 9.70 / 16.37 mm |
| [V128 pass](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=regression#film) · [MP4](../reference/focus/regression-pair.mp4) · [Audit](../reference/focus/regression-pair.json) | West 024 | 3 | 9.15 / 13.25 mm | 11.12 / 21.38 mm |
| [Second camera](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=vision#film) · [MP4](../reference/focus/vision-pair.mp4) · [Audit](../reference/focus/vision-pair.json) | East 005 | 2 | 93.34 / 0.00 mm | 8.93 / 15.69 mm |

At tick 841 in East 005 the overhead image registered 0 of three poses. The oblique view supplied 3 more.

The [selector](../focus_render.py) considers the 108 pairs in case-number order, breaking ties by the fixed family order. For the two outcomes it requires a unique pass and at least one V132 approach. It ranks by the largest change in commanded start or end point for a corresponding push, then by the number of poses restored at that first check. For the camera example it excludes those two layouts and maximizes recovery at the first check of a push, preferring recovery of the target, then the earlier push. These are selected examples. The [full panel](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html#trials) gives the denominator.

The main images use recorded joint positions and rigid transforms in an Isaac Sim scene. Rendering advances **zero physics steps**. The two panels use the same tick axis at 30 fps, with fourfold slow motion near the chosen approach. A pause marks the measurement. The insets show actual RGB camera observations from the evaluation. The overhead view can miss a body completely. The oblique image appears when requested on the same tick. The planar map shows the commanded approach and the last measured target path. The two error traces use the original full-rate recording.

## Four studio recordings

[Low 000](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=low#film) · [MP4](../reference/focus/low-pair.mp4)  /  [High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=high#film) · [MP4](../reference/focus/high-pair.mp4)  /  [West 000](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=west#film) · [MP4](../reference/focus/west-pair.mp4)  /  [East 000](https://lhappycureall.github.io/physical-ai-simulation-lab/focus.html?film=east#film) · [MP4](../reference/focus/east-pair.mp4)

These four films always use case 000. The scene footage is the original V132 studio stream recorded during the run at 15 fps. The overlaid V128 curves come from its paired continuation. A frame timestamp distinguishes a held camera image from current robot motion. The numeric servo requests describe a desired correction to a contact path. They are not a measure of the object's movement.

## Reproduce

Check the published comparisons from the recorded trials without starting Kit. The [verification code](../tools/focus_replay_video.py) checks source identities, the selection rule, the tick sequence, the measured tool position tolerance, the video clock and file hashes. Use the same analysis environment as the [control study](FOCUS_CONTROL.md).

```powershell
$root = 'reference/focus'
python -B -m tools.focus_replay_video $root --verify
python -B focus_render.py $root --direction vision --select
```

For new renders use a fresh output directory and FFmpeg with libx264. The source state and comparison rules are fixed. Renderer and encoder versions can affect pixels.

```powershell
$sim = 'C:/omninverse/python.bat'
$work = 'runs/v132-comparisons'
foreach ($direction in 'gain','loss','vision') {
    & $sim -B -u focus_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE) { throw "Render failed for $direction" }
    python -B -m tools.focus_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE) { throw "Encode failed for $direction" }
}
python -B -m tools.focus_replay_video $root --out "$work/video" --verify
```

The raw studio JPEGs stay in local recording directories. To create fresh studio footage, run the [paired panel with `--studio`](FOCUS_CONTROL.md#rerun-in-isaac-sim) under `$dest` and encode it before cleaning local frames.

```powershell
foreach ($family in 'low','high','west','east') {
    python -B -m tools.focus_video $dest $family
}
```
