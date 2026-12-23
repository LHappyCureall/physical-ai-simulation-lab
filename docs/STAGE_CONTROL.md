# V73 and V76 · Keeping a final approach open

[Inverse search](../stage_lab/backward.py) · [Search budgets](../stage_lab/search.py) · [Ranking](../stage_lab/planner.py) · [Learning](STAGE_LEARNING.md) · [Matched tests](STAGE_RESULTS.md) · [Reproduction](STAGE_REPRODUCE.md)

A short push can bring a target closer to the goal while leaving the paddle on the wrong side of a neighbor. V73 works backward from the desired final contact to find intermediate poses. V76 checks those proposals in the forward model, executes the first action and observes what changed. The controller may move a neighbor before returning to the target. Every contact uses one of five pushes, including the probe.

## A backward search followed by a physical check

1. **Generate a handoff.** On the third and fourth decisions, construct seven target positions 23 or 32 mm behind the goal along candidate headings. Reject positions with no geometric approach to the goal. With three pushes left, also test an earlier pose 40% of the way from the handoff back toward the current target. Keep the current body orientations and neighbors at this stage.
2. **Reach it from here.** For each useful handoff, test three lever offsets. Retain up to 12 target commands. For a neighbor within 118 mm of the goal and at most 13 mm from reset, also try five outward directions and three lever offsets. Nominal travel is capped at the smaller of 15 mm and 85% of its remaining drift allowance. Up to five proposals per neighbor enter screening. The third-push search rewards additional clearance while forecast drift stays below 18 mm.
3. **Roll forward.** GPU screening ranks initial proposals. A CPU six-degree-of-freedom verifier checks the surviving multi-body continuations. The [V74 contact model](STAGE_WORLD.md) corrects target forecasts in a batch. Corrected states influence costs and the next-contact check. Feasibility still comes from the frozen verifier. The corrected path cannot turn a rejected candidate into a feasible one.
4. **Check the next approach.** After the first simulated action, cast 35 target-directed sweeps. The grid combines headings of 0°, ±7°, ±16° and ±28° with lever offsets of 0, ±12 and ±26 mm. The clearance penalty increases as fewer than eight options remain. A neighbor move earns credit only if at least three approaches remain and the simulated continuation reduces target error by more than 8 mm. Once the forecast lands within 9.5 mm, the cost instead rewards that immediate finish.
5. **Act and reobserve.** The return model ranks feasible commands with a bounded contribution from its estimated probability of success. Execute only the first command. The RGB-D controller may adjust a stroke at 7.5 or 15 Hz. Replan from the new observation. On push five, an additional 35 possible directions and offsets include extra travel scaled with estimated friction. These are distinct from the previous 35 diagnostic sweeps.

This is sampled contact reachability. It does not certify a collision-free joint-space path or guarantee that friction will carry the target far enough. Moving a neighbor can also consume the last useful target stroke. The evaluation checks the 20 mm neighbor limit at every 240 Hz physics tick, including transient overshoot.

## Which calls get more computation?

The controller uses the measured gap, current error and estimated friction. A case is difficult when the nearest neighbor is within 82 mm of the goal, estimated friction exceeds 0.37, or target error exceeds 45 mm. The two last decisions use deep search in difficult cases. The first post-probe search and easy cases within 27 mm use light search. Other cases use the normal allocation.

| Tier | Target quota with a continuation | Target quota at the last step | Last-step reviews |
|---|---:|---:|---:|
| Light | 22 | 35 | 5 |
| Normal | 24 | 42 | 6 |
| Deep | 26 | 48 | 6 |
| Fixed control | 23 | 33 | 4 |

The quotas preserve sampled directions and proposals from executed strokes. Neighbor candidates have separate slots. Multi-step searches request 2, 2, 1 and 1 reviews by depth, as available. These are work limits. There is no deadline that discards slow calls. The 100 ms target concerns the measured 95th percentile across **all** calls, including probes, empty searches and stops. Camera acquisition, robot motion and offline rescoring are outside this timer.

## What the controls remove

The [independent ablation](../reference/stage/scores/ablate.json) uses three additional layouts in each of four families. Each of the five modes runs from its own reset.

| Mode | Change from the full controller |
|---|---|
| `noback` | Removes the new inverse proposals, third-push clearance incentive and 35-slot cost. Earlier terminal checks remain active. |
| `noworld` | Uses the nominal model without the V74 correction. The underlying contact verifier stays active. |
| `nolearn` | Zeros the new learned return, policy and reachability adjustments. Earlier learned components remain active. |
| `fixedbudget` | Applies the fixed quotas above at every search. The RGB-D servo remains adaptive. |
| `full` | Runs all four additions. |

A change in rank on a fixed set of candidates is different from removing a module and executing a new trajectory. The recorded alternatives in the [viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage) are forecasts. Only a chosen action has a measured successor. Switch to **Push 3 access** or **Push 4 access** to compare the predicted grid with the next observation. The guide switch affects only the cyan trajectory.

## Did the predicted approaches survive?

[Grid audit](../stage_lab/access.py) · [Slot counts](../reference/stage/access.json)

Each cell compares the same relative heading and offset in the two poses, with the goal line recomputed at each pose. The cells are correlated within trials. The pooled overlap is the number of slots open in both grids divided by the number open in either. Count agreement alone can hide different available directions. Even a completely closed grid can leave options outside this finite sample.

| Settled observation | Compared | Open in both | Forecast only | RGB-D only | Closed in both | Pooled overlap |
|---|---:|---:|---:|---:|---:|---:|
| After push 3 | 90 | 2,314 | 261 | 59 | 516 | 87.85% |
| After push 4 | 70 | 1,660 | 153 | 75 | 562 | 87.92% |
| Total | 160 | 3,974 | 414 | 134 | 1,078 | **87.88%** |

The first count in each row is the number of complete successor observations. The four middle columns count individual slots. Low 023 lost a neighbor track on the third push. It contributes to the main outcome but has no usable successor for this diagnostic.

## Was the fifth push too short?

[Independent decomposition](../stage_lab/approach.py) · [Every pending layout](../reference/stage/approach.json)

All 49 V76 layouts awaiting a fifth push had at least one geometrically open slot in the observed grid. Only 19 had a feasible forecast within 10 mm. The planner executed 45 fifth pushes. Four searches yielded no executable command. **All 17 clear shortfalls occurred in searches without a forecast inside the goal.** The results point to a problem before final ranking. A search may have omitted a useful contact, the prediction may have been wrong, or the remaining motion may have exceeded what one push could deliver. The logs cannot distinguish these explanations on their own.

| Outcome among pending layouts | V46 | V76 |
|---|---:|---:|
| Recovered | 15 | 20 |
| No search | 1 | 0 |
| Search without an executable command | 0 | 4 |
| Neighbor crossed the limit | 4 | 4 |
| More than 10 mm short along the last approach | 20 | 17 |
| Lateral error above 10 mm | 0 | 2 |
| Combined miss with both components within 10 mm | 2 | 2 |
| Total | 42 | 49 |

The analysis uses the line from the **measured target after push four** to the goal. It assigns breaches first, then success, then longitudinal error, lateral error and combined misses in that order. Neither controller overshot by more than 10 mm on this axis among the remaining cases. The [benchmark's overall shortfall](STAGE_RESULTS.md) uses the original direction across all 108 starts. Its denominator and reference axis differ. Use **Short on push 5** in the interactive viewer for examples. A V46 grid was never part of this test.

In [High 008](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#stage), the forecast and next observation agreed on all 35 openings. The closest feasible fifth-push prediction was still 13.59 mm from the goal. V76 finished 14.93 mm away. With this distinction in mind, the next experiment should check whether a proposed third or fourth move leaves enough **achievable travel under the estimated friction**, then verify that prediction with held-out physical continuations.

To recompute these tables from the scored evidence, run `python -m stage_lab.access` and `python -m stage_lab.approach`.
