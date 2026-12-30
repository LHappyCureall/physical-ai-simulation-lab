# V152 · Five Franka recordings

[Interactive viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html#film) · [Film index and hashes](../reference/belief/film-index.json) · [Builder](../tools/belief_video.py)

[**Watch four simulated cameras together**](../reference/belief/film-studio.mp4). This 15 fps film uses the first full-policy case in each scene, fixed before scoring. High 000 passed. Low 000 and East 000 reached the target tolerance and exceeded the displacement limit. West 000 exceeded both limits. Each panel holds its last frame when the arm stops.

[![Franka in four independent Isaac Sim trials](../reference/belief/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=studio#film)

The four comparison films below combine a top view reconstructed from recorded poses with recorded camera exposures. Black background around the segmented camera pixels is intentional. Each comparison starts with a matching probe and then follows independent physical motions. Pose and camera timestamps are shown separately. The video plays at 30 fps with slow motion and a pause at the selected event.

| Clip | What to look for | V148 goal / peak (mm) | V152 goal / peak (mm) |
|---|---|---:|---:|
| [West 016 · two-axis correction](../reference/belief/film-joint.mp4) | Push 2, tick 973. The request adds 4.0 mm forward and 1.5 mm left before smoothing | 8.03 / 11.50 | 6.93 / 12.37 |
| [Low 010 · visual estimate](../reference/belief/film-vision.mp4) | Push 2, tick 1021. The largest XY shift among visible objects is 0.782 mm | 7.46 / 12.82 | 6.43 / 16.32 |
| [Low 021 · gain](../reference/belief/film-gain.mp4) | Push 5, tick 3287. Only V152 meets both limits | 12.75 / 15.23 | 7.52 / 18.85 |
| [Low 014 · regression](../reference/belief/film-loss.mp4) | Push 3, tick 1553. V152 fails both the endpoint and neighbor checks | 9.84 / 19.43 | 30.51 / 21.00 |

The controller film prioritizes simultaneous forward and lateral changes. The vision film prioritizes a measured rotation of at least 30° on any body earlier in that stroke, then the largest visual shift. The 79.62° peak turn in Low 010 is a physical orientation change. Prediction errors are scored separately. The outcome examples use the largest signed changes in the worse of the two normalized constraint values. A video can illustrate a command but cannot isolate its causal contribution.

## Reproduce

With FFmpeg available, run the following from the repository root. The verifier checks the public episode hashes, frame clocks, video decoding and both published copies. The intermediate studio image sequences are only needed for a new encode.

```powershell
python -B -m tools.belief_video reference/belief --select
python -B -m tools.belief_video reference/belief --verify
```

To make a fresh film set after [collecting the paired trials](BELIEF_CONTROL.md), use `python -B -m tools.belief_video runs/new152 --out runs/new152-films` while the studio frames are present. The selected cases depend on those new trials.
