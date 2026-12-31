# V164 · Why did Franka push the neighbor?

[Watch all five films](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#film) · [Controller protocol](EVIDENCE_CONTROL.md) · [Film index and hashes](../reference/evidence/film-index.json) · [Portable review](../examples/v164-review.zip)

On **Low 010**, Franka spent its third push moving the red neighbor by 13.24 mm. The yellow target stayed 90.82 mm from the goal. With two pushes left, the arm brought the target within 5.03 mm and kept both neighbors inside the 20 mm displacement limit.

[![Low 010 at tick 1562. The lower panel shows the target push that lost its lead and the shorter neighbor push that Franka executed.](../reference/evidence/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?film=joint#film)

## Read the two comparisons separately

**The upper panels show two Isaac Sim executions.** V148 and experimental V164 share the same first push, then use their own RGB-D feedback. Both passed Low 010. Across [108 independent pairs](../reference/evidence/scores/paired.json), each passed 54 layouts. V164 gained six passes and lost six. The [scene router](../reference/evidence/eligibility.json) retained V148 in all four scenes.

**The lower panel compares two commands inside V164.** In the [third decision log](../reference/evidence/paired/low/full-010.json), target candidate 2 initially cost 7.018 equivalent mm. The learned return raised that cost to 9.975. Neighbor candidate 3 stayed at 7.861, won the comparison and passed the approach check. Its planned path began 211.88 mm away from the first candidate’s start and took 70.8 ms less. The dash under drift risk means the [contact model](EVIDENCE_RETURNS.md) only scored eligible target pushes here. The neighbor still faced the planner’s safety checks.

The learned return changed the issued command on **16 of 95** reviewed third decisions. To isolate that change, the [action study](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html#impact) pairs two controllers from the same recorded two-push history and reverses their order on the second run. On Low 010, V164 finished 8.23 and 5.37 mm from the goal. Restoring the V148 return term inside V164 (`norl`) gave 5.56 and 6.78 mm. All four executions passed. These repeats confirm a change in contact choice without establishing a gain in success.

## Find each event

The table gives final target error and maximum displacement of either neighbor in millimeters. A pass requires at most 10 mm of final error and at most 20 mm of drift at every physics tick. Push numbers include the probe.

| Recording | V164 push · tick | V148 error / drift | V164 error / drift | What to watch |
|---|---:|---:|---:|---|
| [Low 010 · choice](../reference/evidence/film-joint.mp4) | 3 · 1562 | 6.57 / 16.75 | 5.03 / 14.84 | The blue tool pushes the red neighbor. |
| [High 004 · vision](../reference/evidence/film-vision.mp4) | 2 · 977 | 44.80 / 17.58 | 44.68 / 17.18 | Both planners stopped after this push. |
| [East 016 · gained pass](../reference/evidence/film-gain.mp4) | 5 · 2867 | 14.83 / 16.36 | 8.22 / 15.09 | The fifth push reduced V164’s error from 30.38 mm. |
| [Low 018 · lost pass](../reference/evidence/film-loss.mp4) | 2 · 973 | 9.83 / 17.31 | 46.46 / 8.06 | V164 found no safe descent for push three. V148 completed five pushes. |

On [High 004](../reference/evidence/paired/high/full-004.json), a pre-contact [rotation event score](EVIDENCE_SPIN.md) of 0.988 triggered extra images. Tick 977 falls between regular exposures at 973 and 981. It was the fifth of ten extra frames on that push. The largest difference between the raw and filtered XY estimates was 0.761 mm. Guard suppressed the optional two-axis correction. The displayed 32.8° measures the largest physical turn of any body so far on this push. The separate four-step forecast error averaged 13.77° over [54 complete sequences](../reference/evidence/scores/tails.json).

The [selector](../tools/evidence_video.py) chose the largest change in planned start and end coordinates among issued replacements. For vision it prioritized an extra frame with a visible estimate shift, then a turn of at least 30°, High pushes two or three and the largest shift. The gain and loss examples maximize the change in the worse of the two normalized limits among pairs with opposite outcomes.

## Camera sources and playback

[![Four studio camera views of the simulated Franka arm on layout 000 in Low, High, West and East.](../reference/evidence/film-studio.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/evidence.html?film=studio#film)

The [studio film](../reference/evidence/film-studio.mp4) shows layout 000 in each family at 15 fps. All four passed. Only High requested extra frames, adding five. The four comparison films combine the latest camera image with a top view reconstructed from measured poses. Black backgrounds isolate object pixels. Playback runs at 30 fps with quarter speed and a pause around the selected tick. The clock reads simulation time at 240 Hz. Shorter trials hold their final pose. In the gain and loss films, the pause caption reports the final outcome while the panels show the current state.

## Verify the release

From the repository root, run the first command with standard Python to recount the paired outcomes and the 428 extra frames among 3,503 servo exposures. The next two commands use the [analysis environment](../CONTRIBUTING.md) and FFmpeg.

```powershell
python -I -S examples/v164-review.zip
python -B -m tools.evidence_video reference/evidence --select
python -B -m tools.evidence_video reference/evidence --verify
```

Verification rebuilds the selection and timing from the paired JSON and NPZ records, checks hashes, compares the website copies and decodes all 2,309 frames. For a fresh encode, retain the studio JPEGs from [new runs](EVIDENCE_CONTROL.md#collect-new-runs) and run `python -B -m tools.evidence_video runs/new164 --out runs/new164-films`. The published MP4s and posters are sufficient for playback.
