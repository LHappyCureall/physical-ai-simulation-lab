# V72 · Where did the last ten recoveries go?

[All recorded endpoints](../reference/cycle/finish.json) · [Wider searches](../reference/cycle/late.json) · [Full test](CYCLE_RESULTS.md) · [Video pairs](CYCLE_VIDEO.md)

**The policies were one pass apart after four pushes. They were eleven apart after five.** The scheduled fifth push is a useful place to investigate that difference. These are post hoc diagnostics on the locked benchmark. They did not change any test decision.

## Measure the motion first

The goal is a 10 mm finish and no neighbor farther than 20 mm from reset at any tick. A stopped arm keeps its last measured pose. V46 went from 50 to 68 passes and V72 from 49 to 57. Neither policy lost an existing pass at this step.

| Final opportunity | V46 | V72 |
|---|---:|---:|
| Calls with one push left, including early stops | 72 | 70 |
| Searches with a contact tree | 44 | 40 |
| Strokes actually issued | 44 | 37 |
| Issued strokes whose selected forecast reached 10 mm | 18 | 13 |
| Of those, observed target within 10 mm | 18 | 10 |
| Joint recoveries, across all 108 layouts | 18 | 8 |

The first two rows include calls where no actuation followed. The fourth and fifth rows track the target only. An accurate endpoint can still violate the neighbor limit. The 37 V72 issued fifth pushes give the four-step forecast population after the initial probe.

**On the 25 layouts where both arms actually issued the last push**, V72 began closer to its goal by the median distance, 22.84 mm against 29.41 mm. It finished farther away, 17.01 mm against 9.25 mm. In that subset V72 found no feasible finalist predicted to reach the 10 mm disk on 20 layouts. V46 had 14 such layouts. The policies rescued 4 and 11 layouts respectively. The actual fourth-push states differ between arms, so these observations do not isolate an effect of the last action alone.

## Would more computation have sufficed?

We reconstructed all 40 V72 fifth searches from stored observations, earlier commands, forces and controller state. The [replay](../cycle_lab/late.py) checks the recorded action and finalist pool before varying the search. It leaves the learned weights, workspace and drift veto unchanged. A predicted hit here means that a feasible candidate ends within 10 mm in the corrected nominal lane. It need not reach that endpoint under every material hypothesis.

| Fifth search, same 40 histories | Proposals across search levels | Any predicted hit | Selected a predicted hit | Changed command |
|---|---:|---:|---:|---:|
| Logged, up to 4 reviews | 2,338 | 13 | 13 | 0 |
| Same pool, up to 24 reviews | 2,338 | 14 | 13 | 5 |
| Keep every first-layer proposal, up to 24 reviews | 4,318 | 15 | 14 | 29 |

Removing first-layer pruning added three predicted opportunities and lost one. Refined proposals and diversity selection depend on the first layer, so the later pools are not nested. The unexecuted plans say nothing directly about actual success or compliance with the 100 ms deadline.

## What to test next

Compare earlier obstacle motion against a target-only approach on paired third-push restarts. In [West 014](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#cycle) and [West 000](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#cycle), the controller that moved a neighbor on push three ultimately passed. Both films were selected by outcome. A new prospective test should compare physical branches, record the best verified next contact and charge the full neighbor displacement against the original reset.

## Recompute

```sh
python -m cycle_lab.finish
python -m cycle_lab.late
```

The [endpoint audit](../cycle_lab/finish.py) uses recorded state at every tick, including the true target pose when measuring longitudinal error. Those measurements enter only after execution. The wider search uses the native verifier and the same PyTorch environment as the [full replay](CYCLE_REPRODUCE.md).
