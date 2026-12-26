# V84 · Can Franka leave a safe final push?

[Independent scoring](../bound_lab/score.py) · [Motion replay](../bound_lab/score_replay.py) · [Forecasts](../bound_lab/score_rollout.py) · [Offline checks](../bound_lab/score_report.py)

**V81 ruled out 29 placements that V77 still considered reachable. None had a verified fifth-push hit, and none passed.** Yet the full V84 controller passed only 36 of 108 layouts. The frozen V46 baseline passed 46. Franka had already lost most of that ground by the fourth push.

| Primary outcome | Estimate | 95% interval | Goal |
|---|---:|---:|---|
| V84 joint success | 36/108 (33.33%) | 25.15–42.66% | Missed 65–70% |
| All-call planner P95 | 89.45 ms | 84.21–92.10 ms | Under 100 ms |
| Mean four-step SO(3) error on 39 windows | 9.52° | 6.66–12.86° | Point estimate under 10° |

**V46 remains the default.** V84 ran as a [frozen experimental controller](BOUND_CONTROL.md). The study included no automatic promotion step. The rotation interval crosses the 10° target.

On the [matched layouts](../reference/bound/scores/summary.json), V46 passed 42.59% (95% interval 33.68–52.01%). Both controllers passed 26 and both failed 52. V84 gained ten and lost twenty. Its **−9.26 percentage point** difference has a paired 95% interval from −19.44 to +0.93 points. The exact two-sided McNemar p-value is 0.099. There is no evidence of a reliable success gain.

[Review the 108 pairs offline](../reference/bound/inspect.html) · [Independent component tests](../reference/bound/scores/ablate.json) · [Recorded command forecasts](../reference/bound/rollout.json)

## Where the final push broke down

![Each unresolved V84 placement shown under the V77 and V81 criteria, with the fifth search and final result](../reference/bound/handoff.png)

We replayed two range tests on the **same predicted pose**, keeping the issued V84 action and every other forecast input fixed. V77 judged 51 of 52 unfinished, unbreached placements within reach. V81 judged 22 within reach. The 29 reclassified cases included 20 where Franka still issued the fifth stroke. None succeeded. The controller used the reach estimate as a cost, so it could still select a plan with a poor forecast.

Every fifth search with a feasible predicted hit fell in the 22 positive cases. These comprised 12 layouts, eight of which passed. The other ten positive cases never produced a verified hit. These are predictions under the recorded search budget. A different search or action sequence might succeed. This test cannot prove a physical limit.

| Terminal checkpoint | V46 | V84 |
|---|---:|---:|
| Passed by push four | 37 | 28 |
| Of those, still passing at the end | 36 | 28 |
| Pending after four | 54 | 52 |
| Pending with an issued fifth stroke | 51 | 39 |
| Pending with a verified hit | 23 | 12 |
| Rescued on push five | 10 | 8 |
| Final passes | **46** | **36** |

The two controllers were both pending on 39 layouts. Each recovered seven of those. They had reached different states before their last decisions. On all layouts combined, the eight-pass gap in retained early placements accounts for most of the final ten-pass deficit.

## How the rankings changed

![First-command sensitivity by push and the change in orientation error versus V78](../reference/bound/ranking.png)

Of 303 searches after the opening probe, 284 issued a command. Holding all reviewed candidates and physical checks fixed produced these [paired comparisons](../reference/bound/scores/paired.json). Counts overlap across interventions.

| Fixed-pool change | Plans | First commands | Intended bodies | Layouts with a changed command |
|---|---:|---:|---:|---:|
| Remove V81 range cost | 28 | 28 | 10 | 25 |
| Remove learned pose update | 18 | 16 | 3 | 16 |
| Remove both | 31 | 29 | 9 | 27 |
| Restore V78 in place of V82 | 7 | 6 | 0 | 6 |
| Remove V83 learned costs | 9 | 9 | 0 | 9 |
| Remove risk penalty | 17 | 17 | 0 | 17 |

The [V84 planner](../bound_lab/planner.py) charges for motion of a 40 mm edge when the corrected heading differs from the original forecast. The charge grows as neighbors get closer. V82 changed the cost gap to a distinct competitor on all 257 decisions where a second first command was available. Only six changes were large enough to change the first command. All six retained the original intended body. A changed ranking does not imply a better outcome.

The inverse generator produced 3,609 commands. A command exactly matched a reviewed plan in 12 searches, a feasible plan in ten and the issued motion in three. Other generators may propose identical commands. The 28 command changes in the first row come from removing a cost applied across the reviewed pool.

The median margin to a rival first command was 7.64 mm of planning cost. Restoring V78 shifted that margin by a median of 0.18 mm, with a maximum shift of 2.21 mm. The six command changes were Low 025 on push two, High 011 on four, High 015 on five, West 002 and 020 on two, and East 020 on five. These are score units. They do not measure paddle displacement.

## Deployment and timing

![Matched success, pending layouts, ablations and the distribution of planner latency](../reference/bound/franka.png)

| Family | V46 passes | V84 passes | V46 breaches | V84 breaches | V46 all-call P95 | V84 all-call P95 |
|---|---:|---:|---:|---:|---:|---:|
| Low | 12 | 10 | 5 | 10 | 96.47 ms | 83.68 ms |
| High | 14 | 11 | 4 | 8 | 112.52 ms | 93.72 ms |
| West | 10 | 10 | 3 | 2 | 105.74 ms | 90.80 ms |
| East | 10 | 5 | 8 | 4 | 120.79 ms | 80.48 ms |

All four V84 families met the 100 ms all-call P95 threshold. The largest placement loss came in East, where V84 recorded nine stops without a verified trajectory. Low and High together incurred 18 neighbor violations, twice the nine under V46. West and East partly offset this loss, leaving V84 with 24 breaches against 20 for V46.

V84 modified 19 opening probes. No opening probe had a recorded early contact, compared with 13 for the baseline. On later descents V84 contacted a neighbor once and V46 twice. Preventing contact on descent leaves the subsequent sweep and settling phases as separate risks.

For example, [Low 007](../reference/bound/paired/low/full-007.json) on push three had 8.64 mm of estimated clearance yet produced a 4.104 N·s descent impulse. All 284 V84 post-probe commands had an estimated gap of at least 6 mm. Of the 322 V46 commands, 16 were below this threshold, including the two with recorded descent contacts. As a separate sensitivity check, excluding the 11 pairs with a probe impulse above 5 N·s in either arm leaves V46 with 42 passes and V84 with 32 on 97 layouts. All 108 pairs enter the primary results.

| Planner population | V46 calls | V46 P95 | V84 calls | V84 P95 |
|---|---:|---:|---:|---:|
| All calls | 486 | 110.42 ms | 461 | 89.45 ms |
| Searches | 328 | 114.40 ms | 303 | 92.06 ms |
| Fifth searches | 55 | 126.78 ms | 50 | 73.94 ms |

The paired all-call P95 reduction was 20.98 ms (95% interval 15.76–28.93 ms). V84 had 108 probes, 50 early stops, 19 rejected searches and 284 accepted searches. Seven V84 calls took at least 100 ms. The longest was 126.04 ms on [High 004](../reference/bound/paired/high/full-004.json), push three. V84 reviewed 3.08 candidates per fifth search against 5.65 for V46. The smaller search and fewer verified finishes matter when interpreting faster planning.

## Rotation prediction

![Mean errors by horizon, including repeated contacts and the common four-push subset](../reference/bound/rollout.png)

| Horizon | Windows | Nominal SO(3) | V78 SO(3) | V82 SO(3) | V82 XY error |
|---|---:|---:|---:|---:|---:|
| 1 | 284 | 4.17° | 4.14° | 4.16° | 3.71 mm |
| 2 | 181 | 5.63° | 5.65° | 5.57° | 5.84 mm |
| 3 | 100 | 7.29° | 7.23° | 7.21° | 8.49 mm |
| 4 | 39 | 9.88° | 9.55° | 9.52° | 10.31 mm |

The nominal forecast and the frozen V78 model also fell below 10° on these same 39 sequences. V82 reduced the four-step mean by **0.03° versus V78**, with a paired 95% interval from −0.25° to +0.30°. These results do not establish a reliable improvement. The earlier [V80 study](DRIVE_RESULTS.md) used different layouts, actions and a different subset of complete sequences. Its four-step mean of 14.80° cannot serve as an estimate of what V78 would have done on this test.

For V82, 23 of the 39 four-step predictions fell below 10°. The median was 7.26°, P95 was 23.13° and the maximum was 52.89° on [East 020](../reference/bound/paired/east/full-020.json). Among the 38 repeated-contact sequences the means were 9.19° for V78 and 9.18° for V82.

## Physical component tests

| Controller | Passes / 12 | Breaches | Planner calls | All-call P95 |
|---|---:|---:|---:|---:|
| No V81 inverse proposals or range cost | 6 | 1 | 49 | 83.71 ms |
| No learned pose update | 5 | 0 | 55 | 79.53 ms |
| No V83 learned costs | 5 | 2 | 52 | 89.07 ms |
| No approach filter or added risk cost | 5 | 3 | 48 | 91.53 ms |
| Full V84 | 7 | 0 | 50 | 89.76 ms |

All five variants retained the physics veto. The V81 removal retained V83 probability, policy and value scores. The risk removal kept the V81 range model. Every layout passed by an ablated version also passed under the full policy. Across [these 12 additional layouts](../reference/bound/scores/ablate.json), the full policy gained one or two passes per comparison. The sample is too small to establish a reliable benefit. No V46 comparison ran in this block.

## Physical replay of changed decisions

We restored the six disagreements between V82 and V78, plus the one between V83 and V79. In the [14 open-loop runs](BOUND_CONTROL.md#checkpoint-interventions), the newer rotation model's command finished closer in four of six pairs. A separate [48-run travel test](BOUND_CONTROL.md#physical-range-test) reduced drift breaches from 12 to five across the same 12 starts. These diagnostics do not enter the 108 primary pairs, planning times or ablations.

## Study design

The [frozen schedule](../bound_lab/robot.py) compares V46 and V84 on 108 new layouts. Each starts with one target and two neighbors. Franka has five pushes including the opening probe. A pass requires the final target center to be within 10 mm of the goal in XY. Neither neighbor may move farther than 20 mm from its settled reset center at any 240 Hz physics tick, even during descent, lift and settling.

| Family | Target shape | Neighbor shapes | Target friction | Main seed | Ablation seed |
|---|---:|---|---:|---:|---:|
| Low | 95 | 2, 10 | 0.205 | 84062 | 84072 |
| High | 96 | 4, 54 | 0.455 | 84063 | 84073 |
| West | 97 | 9, 2 | 0.285 | 84064 | 84074 |
| East | 98 | 11, 4 | 0.385 | 84065 | 84075 |

Each family contributes 27 primary layouts and three separate ablation layouts. The four new target shapes differ from the previous 95 even after rotations and reflections. West and East rotate neighbor poses and the goal around the target by −0.13 and +0.13 radians. Shape and friction change together across families. These results cannot isolate a friction effect. The bench uses known tile dimensions, a tabletop and color-based segmentation of calibrated RGB-D frames.

Both controllers receive independent observations from the same reset. Each main layout runs V46 first, then V84. The fixed order and host load can affect runtime. The **100 ms planning target** uses the 95th percentile pooled over all calls, including probes, stops and rejected searches. Candidate generation, GPU screening, high-fidelity verification, model inference and selection are timed. Model warm-up, image acquisition, state estimation, visual servoing and arm motion are outside the clock. We also report search-only latency and the worst call.

The primary success threshold is 65% with 70% as the stretch goal, requiring 71 and 76 passes respectively. Pass rates use Wilson intervals. The exact two-sided McNemar test compares discordant paired outcomes. Paired 95% percentile intervals resample whole layouts within family 5,000 times using seed 15137. This keeps correlated decisions and overlapping forecast windows together.

### What the fifth-push comparison means

A layout is **pending** after four pushes if the goal remains unmet and neither neighbor has crossed its limit. A residual of 10 mm or less from the predicted settled pose on push four counts as a positive reach prediction. After execution the audit recomputes the residual on the next valid RGB-D pose, keeping the earlier material estimates fixed. This checks sensitivity to pose error. We also restore the V77 range test on exactly the same V84 predicted settled pose. V77 and V81 use identical distance coefficients. V77 interpolates along a reachable segment. V81 samples discrete endpoints subject to its risk limit, neighbor-motion proxy and clearance check. No archived command is replaced for this comparison.

A second forecast uses the feasible commands verified during the fifth search. It counts a hit if any of them predicts final error of at most 10 mm. Recovery requires an actual pass after the fifth push. Each controller may arrive at a different state before this last decision.

An early contact is a hand impulse above 10⁻⁷ N·s before horizontal motion. We check descent separately during each post-probe push and compare with the minimum separating-axis gap to any tile from the last observed geometry. A 6 mm geometric margin is an estimate. Only the measured trajectory establishes whether contact or excess drift occurred.

### How the open-loop model is tested

We start at each observed post-probe pose and freeze its material estimate and previous hand impulse. The forecast receives the recorded commands, with no later observations. Those commands came from the live feedback policy. The test measures dynamics conditional on an action sequence and says nothing about executing a four-push plan without feedback.

V78 and V82 receive the same commands, scan geometry and nominal forecast. The checker compares every embedded V78 parameter with the [reference checkpoint](../reference/drive/world/weights.npz). We compute the shortest SO(3) geodesic angle to the settled target at the end of each push, independent of quaternion sign. The primary rotation target is a mean below 10° after all four post-probe pushes. Only layouts that executed five pushes can supply this endpoint. A repeated-contact sequence requires target–neighbor contact onset on at least two distinct pushes.

### How the action comparisons work

The [fixed-pool audit](../bound_lab/score_protocol.py) reranks feasible commands after each intervention, preserving their original order, candidate actions and physics vetoes. Different continuation plans may share a first command. We count changes to queues, first commands and intended bodies separately. Only the full policy's recorded winner ran on each main layout. The physical ablations on 12 different layouts also change future observations and may change the commands offered.

For the spin comparison we keep the cheapest plan for each distinct first command, including its duration. The gap is the cost of the best rival command minus the cost of the recorded first command. We compare that gap under V82 and V78, allowing each command to change its continuation. Only decisions with more than one feasible first command contribute. A negative gap under V78 means another command was cheaper. Exact ties follow review order.

## Audit coverage

The [source inventory](../reference/bound/scores/sources.json) binds 568 files. The [RGB-D sensor replay](../reference/bound/scores/replay.json) reconstructed 1,201 planning decisions, 1,036 pushes and 1,949 visual updates across 276 executions (216 paired and 60 component trials). The archive covers 651,300 physics ticks.

Across all proposed trajectories the online verifier counted 4,560,360 internal ticks, one unconverged evaluation during V84 Low 011 on push two and one fallback during V46 East 008 on push three. These counters include alternatives that Franka did not execute. The separate V84 open-loop forecast replay used 36,240 nominal verification ticks with no fallback or unconverged evaluation.

## Recheck the study

Run the following from the repository root. The first command needs only Python 3.10 or newer. Add `--csv pairs.csv` to write a new primary CSV. For a single sensor replay append `--block paired --split west --case 0 --mode full` to the third command. The full replay needs the [analysis environment](../CONTRIBUTING.md), native verifier and CUDA to reproduce the recorded GPU path.

```sh
python -m bound_lab.score_report reference/bound
python -m bound_lab.score reference/bound
python -m bound_lab.score_replay reference/bound
python -m bound_lab.score_rollout reference/bound
python -m unittest discover -s tests -p "test_bound_score.py"
```

To audit a new capture directory, replace `reference/bound` with its path. Run the physical, sensor and forecast audits with `--publish` once each before the standard-library check. The audits refuse to replace existing evidence. Generate the charts and offline page with `python -m bound_lab.score_figure ROOT`.
