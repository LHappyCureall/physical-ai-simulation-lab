# V148 · Five recordings from the paired trials

[Video explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/repeat.html#film) · [Index and checksums](../reference/repeat/film-index.json) · [Builder](../tools/repeat_video.py)

**[Watch all four camera views](../reference/repeat/film-studio.mp4)** together. The film uses every family's first full-policy run, captured by an oblique Isaac Sim camera at 15 Hz. Each view holds its own last frame after the motion stops. All four happened to pass. These four runs are not a random sample of the 108 trials.

The other films show measured 240 Hz positions projected onto the table alongside the corresponding segmented camera pixels. They reconstruct geometry from the archived records. The highlighted point is an actuator request, with the camera clock and target pose reported separately. The comparison runs share a physical start and then evolve independently. During a 0.7 s interval around the highlighted sample the video slows to quarter speed, with a pause on the sample itself.

| Recording | Focus | V144 final / peak (mm) | V148 final / peak (mm) |
|---|---|---:|---:|
| [Low 011 · brake](../reference/repeat/film-early.mp4) | Push 2, tick 965. The added guard requests 4.91 mm less travel | 18.60 / 16.16 | 16.45 / 17.04 |
| [West 024 · lateral](../reference/repeat/film-lateral.mp4) | Push 4, tick 2222. Steering adds 1.60 mm toward the left of the push | 7.37 / 15.10 | 7.62 / 14.58 |
| [West 010 · gain](../reference/repeat/film-gain.mp4) | Push 5, tick 2829. V148 reaches the goal with both neighbors inside the limit | 30.75 / 25.86 | 4.38 / 16.23 |
| [High 004 · loss](../reference/repeat/film-loss.mp4) | Push 5, tick 2839. V148 misses the 10 mm tolerance | 3.29 / 11.16 | 11.43 / 19.08 |

The selector prioritizes early trims followed by an inherited warning, then larger trims. It selects the largest absolute lateral change separately. Within gains and losses, it chooses the largest change in final error or peak drift. No additional early or lateral correction fired in either of the two opposite-outcome examples. The films illustrate events, and the [full panel](REPEAT_RESULTS.md) measures performance.

## Check the films

From the repository root in the [analysis environment](../CONTRIBUTING.md), with FFmpeg on PATH, run the commands below. Verification uses the public files and does not need the intermediate studio frames.

```powershell
python -B -m tools.repeat_video reference/repeat --select
python -B -m tools.repeat_video reference/repeat --verify
```

For a complete [new capture](REPEAT_CONTROL.md) with the studio frames still present, use `python -B -m tools.repeat_video runs/new148 --out runs/new148-films`. A new physical run can select different examples. The generator requires actual control activations and at least one gain and loss. It will stop if a category has no evidence.
