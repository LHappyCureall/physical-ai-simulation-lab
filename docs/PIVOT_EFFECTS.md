# V136 · Which learned commands did Franka execute?

[Policy training](PIVOT_POLICY.md) · [Independent comparison](PIVOT_RESULTS.md) · [Command audit](../reference/pivot/effects.json) · [Audit code](../pivot_lab/actor_audit.py)

Franka used a learned endpoint on **9 of 108** independent layouts. Five of these runs passed. Two exceeded the neighbor limit during that push. Both the V132 and V136 controllers passed the same five of the nine layouts. The learned command therefore changed what the robot executed, with no observed change in pass status on this selected subset.

## Where candidates dropped out

The [V134 actor](../pivot_lab/actor.py) adds at most three target commands to the third search. Each starts from an existing proposal and shifts its endpoint by 4 mm. The original command remains available. The [planner](../pivot_lab/planner.py) selects a queue and can withdraw before descent. Only a match to the stored physical command counts as execution.

| Stage | Distinct third commands | Layouts |
|---|---:|---:|
| Added after filtering | 268 | 90 |
| Entered the five-material review | 33 | 31 |
| Passed its drift limit | 32 | 30 |
| Passed the subsequent planning vetoes | 32 | 30 |
| Selected before approach | 9 | 9 |
| Issued after approach checks | 9 | 9 |

Across 93 third searches, the actor considered 2,969 eligible parent contacts. Its support and directional tests retained 2,207 shifts, and the geometry screen retained 2,179. Removing duplicates and enforcing the per-search cap left 268 commands. One contact can head several queues. Each row counts it once within its layout. In a short-contact retry, the audit checks the original candidates against the rejected primary search.

The largest reduction after generation occurred **before** material review. Of 268 proposals, 235 never entered that review. The actor offered 135 right and 133 left shifts. The planner reviewed 21 right and 12 left, then issued eight right and one left. The small number of executions limits any inference about direction.

## The nine physical executions

All distances are in millimeters. Positive shifts move left relative to the parent command. The cost margin compares the winning queue with the cheapest unblocked, previously reviewed queue that excludes these additions. It uses the same finalists and the planner's distance-equivalent cost. Removing additions before search could change the finalist set.

Each winner contained one stroke. The push-three column compares predicted neighbor drift with the largest measured drift from the reset during that stroke, including lift. The final columns report terminal target error and peak neighbor drift over **all** strokes. A pass requires error ≤10 and drift ≤20.

| Trial log | Shift | Cost margin | Push 3 predicted / measured drift | V136 error / drift | V132 error / drift |
|---|---:|---:|---:|---:|---:|
| [low 014](../reference/pivot/paired/low/full-014.json) | -4 | 1.09 | 18.45 / 16.46 | 7.76 / 16.46 | 6.97 / 16.75 |
| [low 024](../reference/pivot/paired/low/full-024.json) | -4 | 0.33 | 18.19 / 7.97 | 15.53 / 14.76 | 14.75 / 17.98 |
| [high 000](../reference/pivot/paired/high/full-000.json) | -4 | 4.11 | 9.37 / 27.16 | 16.69 / 27.16 | 10.62 / 18.19 |
| [high 007](../reference/pivot/paired/high/full-007.json) | -4 | 6.50 | 15.15 / 15.69 | 5.86 / 15.69 | 8.13 / 15.94 |
| [high 018](../reference/pivot/paired/high/full-018.json) | -4 | 1.12 | 11.29 / 7.07 | 12.08 / 9.10 | 10.49 / 8.75 |
| [high 025](../reference/pivot/paired/high/full-025.json) | +4 | 2.26 | 7.76 / 9.07 | 4.11 / 9.07 | 4.22 / 7.31 |
| [west 004](../reference/pivot/paired/west/full-004.json) | -4 | 0.26 | 13.53 / 9.86 | 6.98 / 9.86 | 6.54 / 10.42 |
| [east 004](../reference/pivot/paired/east/full-004.json) | -4 | 5.44 | 16.46 / 23.59 | 12.03 / 23.59 | 11.05 / 23.51 |
| [east 018](../reference/pivot/paired/east/full-018.json) | -4 | 0.89 | 7.99 / 5.52 | 7.32 / 5.52 | 6.69 / 5.38 |

[Watch High 000](../reference/pivot/high-pair.mp4) around 6.6 seconds. The winning command had a predicted peak of 9.37 mm. The neighbor crossed 20 mm during the push at physics tick 1,579, then reached 27.16 mm on lift at tick 1,596. The film samples 15 frames per second. The [240 Hz recording](../reference/pivot/paired/high/full-000.npz) supplies the event times. East 004 also crossed the drift limit on push three. Both cases motivate testing the predicted drift during approach, contact and lift on held-out, executed candidates.

## What can be attributed to the actor?

The nine starts were selected by the controller's own decisions. V132 and V136 shared a measured first push and could reach different states by the third decision. For example, on High 000 their respective peak drifts through push two were under 0.01 mm and 5.63 mm. A matched initial layout alone cannot establish the effect of a particular endpoint shift. [V133](PIVOT_BRANCHES.md) addresses that question by fixing the measured state after two pushes.

The [physical ablation](../reference/pivot/ablate/) disabled the actor on 12 additional layouts. Both `full` and `noactor` passed the same six, with two drift breaches under `full` and three under `noactor`. The full controller generated 21 alternatives on seven starts. Two reached material review. **None was issued on these 12 starts.** Adding candidates can still affect which other queues receive review slots.

Both arms issued identical first and second nominal commands on all 12 layouts. Their observed positions already differed after push two. The largest XY discrepancy across the three bodies per layout ranged from 0.12 to 3.59 mm, with a median of 0.65 mm. On East 001 the extra breach occurred in the arm without proposals. Assigning that difference to the actor would overlook the earlier state differences. A stronger test would restore the same post-second-push state and replay both the winning shift and the best verified alternative.

## Recount the commands

In the [analysis environment](PIVOT_CONTROL.md), run these checks from the repository root. The default audit verifies the model and input digests, recomputes proposal preferences and geometry, follows each stored queue, checks dispatch against recorded action arrays and compares the result with the published receipt.

```bash
python -B -m unittest discover -s tests -p "test_pivot_actor*.py"
python -B -m pivot_lab.actor_audit reference/pivot
```

To inspect how the third push compared with the drift forecast, read each linked plan and its synchronized recording.

```python
import json
from pathlib import Path
import numpy as np

root = Path("reference/pivot")
receipt = json.loads((root / "effects.json").read_bytes())
for family, case in receipt["summary"]["issued_layouts"]:
    stem = root / "paired" / family / f"full-{case:03d}"
    plan = json.loads(stem.with_suffix(".json").read_bytes())["plans"][2]
    chosen = plan["horizon"]["finalists"][plan["descent128"]["selected"]]
    assert len(chosen["commands"]) == 1
    with np.load(stem.with_suffix(".npz")) as z:
        xy = z["state"][:, 1:, :2].astype(float)
        start, stop = z["ticks"][2:4]
        drift = 1000 * np.linalg.norm(xy[start:stop+1] - xy[0], axis=-1)
    print(f"{family} {case:03d}   {chosen['peak_mm']:.2f} / {drift.max():.2f} mm")
```
