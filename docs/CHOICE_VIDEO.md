# V160 · Which third push did Franka execute?

[Watch the five films](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#film) · [Film index and hashes](../reference/choice/film-index.json) · [Controller protocol](CHOICE_CONTROL.md) · [Video builder](../tools/choice_video.py)

Start with [High 019](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film). The learned return changed the third command, and the arm executed it. The target still finished 11.18 mm from its goal, outside the 10 mm limit.

[![High 019 showing the measured V148 and V160 executions above two candidate paths from the V160 shortlist](../reference/choice/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film)

## Three comparisons to keep separate

1. **The upper panels show two measured executions.** The left panel follows V148 (`v148`) and the right follows V160 (`full`). They share a probe, then each controller acts on its own camera stream. Both ran on [all 108 layouts](../reference/choice/scores/paired.json). V148 passed 73 and V160 passed 71, with two gains and four losses. The [scene router](../reference/choice/scores/routes.json) kept V148 in every scene.
2. **The lower panel on push three compares two plans inside V160.** On [High 019](../reference/choice/paired/high/full-019.json), candidate 0 had the lowest cost using the prior return estimate. With learned returns, candidate 4 won and passed the approach check. The start and end of its planned paddle path moved by 38.79 and 20.41 mm respectively. Both durations were 381.25 ms. The yellow path shows what the prior scoring rule favored on this shortlist. The green path shows the command issued by V160.
3. **Separate physical replays test the effect of that choice.** In the [action study](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#impact), V160 and its no-credit variant (`norl`) start from the same two-push history. On High 019 these fresh executions ended 11.14 and 12.03 mm from the goal respectively. Both failed. Across [all four changed commands](../reference/choice/scores/impact.json), neither variant gained or lost a pass against the other. The V148 pass in the film cannot be attributed to disabling the learned return.

## Four paired recordings

A pass requires goal error at most 10 mm and displacement of each neighbor at most 20 mm throughout the run. The two numerical columns report final goal error followed by peak neighbor displacement in millimeters. The selected tick refers to the V160 physics clock at 240 Hz.

| Clip | What to watch | V148 goal / peak | V160 goal / peak |
|---|---|---:|---:|
| [High 019 · push choice](../reference/choice/film-joint.mp4) | Push 3, tick 1650. Compare the candidate costs and paddle paths. V160 fell short. | 7.60 / 16.30 | 11.18 / 16.26 |
| [High 025 · vision](../reference/choice/film-vision.mp4) | Push 2, tick 1005. The largest visible XY estimate shift was 0.635 mm. Both passed. | 6.29 / 17.71 | 9.38 / 17.41 |
| [West 003 · gained pass](../reference/choice/film-gain.mp4) | Push 5, tick 2851. V148 missed both limits. V160 met both. | 18.97 / 22.23 | 9.04 / 17.69 |
| [Low 000 · lost pass](../reference/choice/film-loss.mp4) | Push 4, tick 2256. V160 had already crossed the drift limit at tick 2223. | 8.41 / 18.27 | 27.66 / 23.29 |

Each comparison combines recorded camera exposures and a top view reconstructed from measured poses. Black areas around object pixels come from segmentation. The 30 fps films slow to quarter speed around the selected exposure and pause there. The last image holds when one arm finishes first.

The push-choice clip uses the largest distance across the four start and end coordinates among distinct third commands that survived the approach checks. The visual clip prioritizes a physical turn of at least 30° on any body, then pushes two and three in High, then the largest visible estimate shift. By the highlighted exposure on High 025 the largest turn had reached 46.73°. The [rotation study](CHOICE_SPIN.md) measures forecast error separately. The gain and loss examples maximize the change in the worse of the two normalized constraint values among opposite outcomes.

## Four scenes on one clock

[![Four Isaac Sim camera views of the first V160 trial in each scene](../reference/choice/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=studio#film)

[Watch the studio recording](../reference/choice/film-studio.mp4). Each panel shows V160 on layout 000 in its scene at 15 fps. West and East passed. High missed the goal with 17.87 mm of error. Low missed both limits and is also the lost-pass example above.

## Verify the recordings

From the repository root, use the [analysis environment](../CONTRIBUTING.md) with FFmpeg on PATH. Verification checks the selected records, source and timeline hashes, decoded frame counts, posters and website copies.

```powershell
python -B -m tools.choice_video reference/choice --select
python -B -m tools.choice_video reference/choice --verify
```

To encode a fresh set, retain the studio frames from [new simulations](CHOICE_CONTROL.md) and run `python -B -m tools.choice_video runs/new160 --out runs/new160-films`. The selected cases can change with the new trajectories.
