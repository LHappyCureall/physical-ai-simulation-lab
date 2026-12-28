# V113 and V116 · Remaining pushes and terminal reachability

At the third push Franka has three actions left, including the one it is planning. At the fourth it has two. A move that reduces the goal error might still leave too much work for the final push. The new policy forecasts that risk before search and compares predicted next poses within each candidate batch.

## How to reproduce

From the repository root, use the project Python environment and the published V60–V116 captures. The commands run on CPU. They read the published checkpoints and compare outputs without modifying them.

```bash
python -B -m unittest discover -s tests -p "test_reserve_reach*.py"
python -B -m reserve_lab.reach_train
python -B -m reserve_lab.reach_audit
```

The [training record](../reference/reserve/learning/training.json) includes the input hashes, both update traces, retention decisions and holdout scores. The [paired audit](../reference/reserve/reach.json) includes the separate V112 and V116 forecasts for every decision that reached material inference on push three or four.

## What the model learns

The controller sees RGB-D estimates for the three planar centers, their initial positions, the target goal, the remaining action count and the inferred friction. [The encoder](../reserve_lab/reach.py) builds 22 features, including the gap from the goal segment to the closest neighbor and the remaining neighbor displacement margin. For candidate scoring it adds a flag and geometry from the nominal first predicted pose. A 24-unit tanh network shares parameters across both views. Logged future states provide the labels only.

| Output | Label from the Franka trajectory |
| --- | --- |
| Success | Final target error at most 10 mm and maximum neighbor displacement at most 20 mm over **every** physics tick |
| Shortfall | Positive part of final target error minus 10 mm |
| Progress | Target distance immediately before this action minus distance immediately after it, in mm |
| Urgency | Progress below the quota, or a neighbor already beyond 20 mm at any tick up to and including this action |

For distance `d` in millimeters and `r` pushes left, the quota is `max(d − 10, 0) / r`. A planner stop after material inference counts as zero progress and contributes only the pre-search row. Exits before material inference never invoke the model. The geometry label can be zero on a failed episode if the robot reached the goal but moved a neighbor too far.

At inference time, urgency of at least 0.40 or predicted shortfall of at least 6 mm enables extra target-directed contacts. The [controller](../reserve_lab/planner.py) also scores nominal first poses on both pushes even when the expansion stays off. The score in millimeters is `−5 × success + 2 × shortfall / 20 − 2 × progress / 30 + 2 × urgency`. The controller subtracts the batch mean and clips the result to ±3 mm before adding it to the cost. The downstream physical review still controls admissibility.

## Offline continual updates

The [loader](../reserve_lab/reach_data.py) verifies both controller arms against the archived source hashes. It reads 3,024 episodes from 14 historical paired panels. Layout indices 0–21 in each scene train the network, 22–23 govern retention and 24–26 measure historical holdout performance. Both arms, both pushes and both views of a decision stay together. V116 gate, paired and ablation captures never enter the optimizer.

| Split | Pre-search decisions | Stops in those decisions | Issued commands |
| --- | ---: | ---: | ---: |
| Fit | 3,603 | 73 | 3,530 |
| Retention | 326 | 8 | 318 |
| Historical holdout | 491 | 9 | 482 |

The [optimizer](../reserve_lab/reach_train.py) starts with 540 Adam steps on V60–V92, then adds V96–V104 and V108–V112 in two rounds of 180 steps apiece. Each update batch contains 48 draws from the new cohort, 64 uniform historical draws and 16 additional historical failure draws. The historical mixture receives inverse sampling weights to preserve the historical success rate in expectation. The two rounds together make 5,760 explicit failure draws with replacement. Training uses cross-entropy for the two probabilities and squared loss for the two distances. All weights are frozen before the new physical tests.

A trial must pass checks on previous cohorts and on all available cohorts in the retention split. The allowed increases are 0.010 for each Brier score, 0.40 mm for shortfall MAE and 0.50 mm for progress MAE. Both updates passed. Round two raised combined retention shortfall MAE from 5.421 to 5.794 mm, close to the rollback threshold.

### Historical holdout

| Decision view | Weights | Joint Brier ↓ | Urgency Brier ↓ | Shortfall MAE, mm ↓ | Progress MAE, mm ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Before search | Initial | 0.1984 | 0.2191 | 7.69 | 11.87 |
| Before search | Updated | 0.1999 | 0.2193 | 7.65 | 11.84 |
| Issued command | Initial | 0.1663 | 0.0938 | 5.56 | 3.31 |
| Issued command | Updated | 0.1599 | 0.0903 | 5.70 | 3.06 |

The updates improved joint prediction and immediate progress for issued commands. Pre-search success was overestimated at 56.7% versus 49.1% observed, and both pre-search Brier scores increased slightly. Each issued-command forecast uses the recorded **verified** first pose. Online ranking sees a cheaper nominal prediction before verification. The holdout errors therefore describe a retrospective check on selected commands. They do not establish accuracy for discarded candidates or the success rate of a different policy.

## How to read the paired audit

The [audit](../reserve_lab/reach_audit.py) reconstructs each V116 pre-search forecast, verifies candidate admission and compares the forecast with recorded physical outcomes. V112 forecasts are retrospective. The V112 controller never used this model. The command columns use the verified first pose in each arm. Each pre-search observation contributes one row, even if the controller tried recovery. Initial queue counts include repeated first commands when a queue has several possible continuations. The `reviewed_unique` and `feasible_unique` fields count distinct first commands within each search instead. A short recovery command cannot inherit a rejected primary contact's tag.

The quota shortfall is the positive part of quota minus observed signed progress. It differs from terminal shortfall. A missed quota may precede a successful correction. Rows from two pushes in the same layout can also share a terminal outcome, so decision-level calibration and layout-level task success have different denominators.

For the nearest contrasts, both controllers must have entered the same push on the same reset. A changed action requires at least one start or end point differing by more than 2 mm, a duration difference above 20 ms, or a dispatch in only one arm. Contrasts are sorted by the largest observed center separation across the three bodies. Similar centers can still have different orientations, contact histories and friction estimates. A paired difference cannot isolate the effect of a single early contact.

## Results on 108 new paired layouts

**Ten of eleven early contacts met their immediate quota, yet only four of those eleven layouts finished successfully.** The model helped identify actions that move the target. Its progress signal alone gives little assurance that the rest of the operation will succeed.

### Where early contacts drop out

Each cell counts searches with at least one early candidate at that stage. The first four rows partition the 51 expansions by scene. The next two partition them by push.

| Searches | Triggered | Proposed | Kept by GPU | Physically reviewed | Feasible | Issued |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 7 | 7 | 7 | 6 | 6 | 4 |
| High | 3 | 3 | 3 | 2 | 2 | 1 |
| West | 28 | 28 | 28 | 14 | 11 | 2 |
| East | 13 | 13 | 13 | 9 | 8 | 4 |
| Push three | 33 | 33 | 33 | 21 | 18 | 6 |
| Push four | 18 | 18 | 18 | 10 | 9 | 5 |
| **All expansions** | **51** | **51** | **51** | **31** | **27** | **11** |

All 51 expansions retained an early contact after GPU screening. In 20 searches none reached physical review. In another 16, a feasible early contact existed but the robot issued a different command. This was most pronounced in the west scene, where early candidates reached review in half the expansions and were selected in only 2 of 11 searches with a feasible early option.

Counting proposals individually gives 3,503 new contacts and 791 retained. The planner reviewed 56 queues with 47 distinct first contacts across searches. Of these, 44 queues with 38 distinct first contacts were feasible. The audit keeps these counts separate from the search counts above.

### Progress and calibration

| Controller and push | Searches | Issued | Below quota | Mean quota, mm | Mean actual progress, mm | Mean quota shortfall, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V112 third | 96 | 95 | 15 | 11.35 | 26.01 | 1.58 |
| V116 third | 96 | 95 | 14 | 11.22 | 25.52 | 1.15 |
| V112 fourth | 48 | 47 | 17 | 8.88 | 12.12 | 1.82 |
| V116 fourth | 51 | 49 | 17 | 8.65 | 9.77 | 3.34 |

The controllers reached different subsets of layouts. Restricting the comparison to the same reset and push preserves the pattern. On 93 matched third pushes, average shortfall fell from 1.58 to 1.14 mm. On 43 matched fourth pushes it rose from 1.97 to 3.17 mm. A few large misses matter because progress above quota cannot cancel another decision's deficit.

| Arm and view | Decisions | Predicted joint | Observed joint | Joint Brier | Urgency Brier | Shortfall MAE, mm | Progress MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V112 pre-search replay | 144 | 65.5% | 63.2% | 0.1823 | 0.1757 | 5.52 | 9.57 |
| V116 pre-search | 147 | 64.4% | 63.3% | 0.1441 | 0.1518 | 5.91 | 9.16 |
| V112 issued, verified pose | 142 | 68.9% | 64.1% | 0.1424 | 0.0690 | 3.56 | 2.57 |
| V116 issued, verified pose | 144 | 67.2% | 64.6% | 0.1009 | 0.0641 | 3.63 | 2.28 |

The V116 pre-search forecast put urgency at 31.0% on average versus 24.5% observed. Fourth-push success was also optimistic at 59.9% predicted versus 52.9% observed. The two arms used the same frozen evaluator on different trajectories. Their Brier scores therefore reflect both policy behavior and the difficulty of the states each controller visited.

### Two close comparisons

Among 136 matched searches, 114 dispatches differed by the movement or duration threshold above. Two examples with opposite final outcomes show why the next model should consider the remaining sequence and neighbor clearance together.

| Layout | Push | Maximum center gap before action | Extra V116 progress | V112 final error / peak drift | V116 final error / peak drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| [East 026](../reference/reserve/paired/east/full-026.json) | 4 | 0.30 mm | +3.98 mm | 10.89 / 18.03 mm | 7.28 / 17.66 mm |
| [Low 019](../reference/reserve/paired/low/full-019.json) | 3 | 1.81 mm | +4.04 mm | 9.91 / 18.75 mm | 15.74 / 25.95 mm |

The audit retains two unusual stops. V112 west 020 reached material inference at push four with no admissible contact, giving zero progress and no command forecast. V116 [west 001](../reference/reserve/paired/west/full-001.json) lost one neighbor's RGB-D pose **after** push three. The controller had a valid pre-action observation and the physical state stream remained complete. The audit records −0.53 mm progress and 34.06 mm terminal error, flags the missing pose and adds no fourth decision.
