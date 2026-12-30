# V156 · Five Franka recordings from the paired trials

[Interactive viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#film) · [Film index and hashes](../reference/steady/film-index.json) · [Builder](../tools/steady_video.py) · [Trial protocol](STEADY_CONTROL.md)

Start with [High 007](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=loss#film). V156 kept the neighbors closer to their starting positions than V148 did, yet finished 46.61 mm from the goal after using all five pushes. A pass requires a final target error of at most 10 mm and no more than 20 mm of displacement for either neighbor at any point.

All four scenes [kept V148 after qualification](../reference/steady/eligibility.json). We still ran both controllers on every independent layout. The films show experimental V156 executions from those comparisons. Across [108 matched pairs](../reference/steady/scores/summary.json), V156 gained five passes and lost nine, finishing with 64 passes against 68 for V148.

## Four scenes on the same clock

[![Four Isaac Sim cameras recording Franka on the first layout of each scene](../reference/steady/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=studio#film)

[Watch the four camera recordings together](../reference/steady/film-studio.mp4). The 15 fps film shows V156 on layout 000 in each scene. High and West passed. Low and East finished 26.12 mm and 34.05 mm from the goal respectively. All four stayed within the neighbor limit. Each panel holds its final image after that trial ends.

## Read the paired clips

Each comparison begins with the same physical probe and then follows two independent executions. The camera view shows the latest recorded exposure. During visual feedback, only segmented object pixels are retained against black. The adjacent top view reconstructs motion from measured body poses. The 30 fps videos slow to quarter speed around the selected event and pause at the indicated 240 Hz physics tick.

The columns show final target error followed by the largest neighbor displacement over the entire trial, in millimeters.

| Clip | What to look for | V148 goal / peak | V156 goal / peak |
|---|---|---:|---:|
| [High 022 · two-axis correction](../reference/steady/film-joint.mp4) | Push 3, tick 1595. V156 requests 2.58 mm more travel and 0.97 mm left. Both controllers pass. | 7.08 / 16.49 | 7.35 / 16.55 |
| [High 011 · visual estimate](../reference/steady/film-vision.mp4) | Push 2, tick 1005. The largest XY correction among visible objects is 0.701 mm. | 11.71 / 16.41 | 2.91 / 15.62 |
| [West 009 · gained pass](../reference/steady/film-gain.mp4) | Push 4, tick 2191. V156 brings the target inside the goal tolerance with 16.99 mm peak drift. | 19.42 / 15.28 | 3.31 / 16.99 |
| [High 007 · lost pass](../reference/steady/film-loss.mp4) | Push 5, tick 3231. V156 falls short while both neighbors remain inside the limit. | 4.52 / 16.91 | 46.61 / 10.99 |

The two-axis film prioritizes simultaneous forward and lateral changes. In [High 022](../reference/steady/paired/high/full-022.json), the uncertainty adjustment retains 64.45% of the proposed increment before actuator smoothing. The vision film prioritizes a rotation of at least 30° on any of the three objects since that push began. High 011 had reached 30.83° by the highlighted exposure. This is a measured physical turn. The [rotation study](STEADY_SPIN.md) evaluates prediction error separately.

Both selectors favor pushes two and three in the high-friction scene among qualifying events. For the gain and loss clips, the selector looks for opposite outcomes, then ranks the change in the larger of the two ratios, goal error divided by 10 mm and peak drift divided by 20 mm. These selected examples illustrate behavior. They cannot establish which controller component caused a change in outcome.

## Reproduce the selection and verify the files

Run from the repository root in the [analysis environment](../CONTRIBUTING.md) with FFmpeg on PATH. Verification checks the recorded sources, frame clocks, video decoding, poster integrity and both published copies. It can run without the intermediate studio images.

```powershell
python -B -m tools.steady_video reference/steady --select
python -B -m tools.steady_video reference/steady --verify
```

After [collecting a fresh panel](STEADY_CONTROL.md#collect-new-physical-executions), keep the studio frames available and use `python -B -m tools.steady_video runs/new156 --out runs/new156-films`. A new run can select different examples.
