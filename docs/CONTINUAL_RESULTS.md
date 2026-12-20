# V52 · Can a contact forecast improve Franka placement?

[Scheduled layouts](../continual_lab/robot.py) · [Controller](../continual_lab/planner.py) · [Physical scoring](../continual_lab/score.py) · [Forecast audit](../continual_lab/score_events.py) · [RGB-D replay](../continual_lab/score_replay.py)

**V52 met the search-time target and missed the placement target.** It passed 46 of 108 paired layouts (42.6%), compared with 48 for V46 (44.4%). The largest change came in the last push. V52 had six more passes after four pushes, but V46 recovered eight more cases on push five. The evidence favors keeping V46 as the comparison policy while testing ways to leave an achievable final push.

[Paired scores](../reference/continual/scores/paired.json) · [Ablation scores](../reference/continual/scores/ablate.json) · [Summary](../reference/continual/scores/summary.json) · [Offline viewer](../reference/continual/inspect.html) · [Capture hashes](../reference/continual/scores/sources.json)

![Franka placement, paired outcomes, same-action errors, ablations and online search times](../reference/continual/franka.png)

[Watch the recorded-state comparison](CONTINUAL_VIDEO.md) · [Two original recordings and interactive results](https://lhappycureall.github.io/physical-ai-simulation-lab/#results) · [Download the review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v52-review.zip) · [Fresh Isaac Sim commands](CONTINUAL_REPRODUCE.md) · [V51 training](CONTINUAL_LEARNING.md)

## Paired outcomes

| Primary measure | V46 | V52 |
|---|---:|---:|
| Joint passes and Wilson 95% interval | 48/108, 35.4–53.8% | 46/108, 33.7–52.0% |
| Low / high friction passes, each out of 54 | 20 / 28 | 20 / 26 |
| Final target within 10 mm | 51 | 48 |
| Neighbor exceeded 20 mm | 23 | 18 |
| Mean final target error | 20.00 mm | 21.29 mm |
| More than 10 mm short along the goal line | 34 | 38 |
| Search P95 and 95% interval | 112.62 ms [107.20, 116.62] | 116.41 ms [111.88, 119.42] |
| Searches at or above 120 ms | 5/324 | 9/322 |

Both controllers passed 40 layouts and both failed 54. V52 gained six passes and lost eight, a change of **−1.85 percentage points** (paired 95% interval −8.33 to +4.63, exact McNemar p = 0.791). V52 had five fewer breaches, with a paired reduction of 4.63 points (−3.70 to +12.96). Search P95 rose by 3.78 ms (−0.56 to +8.13). These differences remain uncertain.

### Where the final push mattered

| Checkpoint | V46 | V52 |
|---|---:|---:|
| Passing through push 3, including earlier stops | 25/108 | 23/108 |
| Passing through push 4, including earlier stops | 36/108 | 42/108 |
| Actual fourth push executed, no breach, still outside goal | 49 | 46 |
| Of these, at least one feasible forecast inside goal on push 5 | 16 | 8 |
| Of these pending trials, eventual passes | 12 | 4 |
| Of these pending trials, more than 10 mm short after push 4 | 29 | 35 |
| Passes from those short positions | 3 | 2 |

All passes held from the fourth checkpoint to the end. The pending subsets differ by policy. Restricting to the 36 layouts pending for **both** controllers, V46 found a feasible predicted hit on seven and passed four. V52 found one on five and passed two. This suggests testing whether an earlier action can preserve a reachable contact without spending the remaining neighbor clearance.

Among the eight lost passes, five breached the neighbor limit, two reached the final push without a feasible predicted hit, and one missed after a predicted hit. Of the six gains, V46 had four breaches, one search rejection and one final search without a feasible predicted hit. Across all 62 V52 failures, 35 ended without such a hit, 18 breached the displacement limit, eight stopped early without a breach and one missed after predicting a hit.

For concrete examples, download the [offline viewer](../reference/continual/inspect.html) and open it locally. In **Low 018**, the final target errors are almost identical (7.40 and 7.38 mm), but V52 holds drift to 15.33 mm versus 21.00 mm. In **High 029**, V52 ends closer to the goal (3.59 versus 5.50 mm) yet fails with 20.85 mm peak drift. The viewer aligns stroke numbers. Solid lines follow measured target motion and dashed lines show the planned queue.

### Was the forecast itself better?

The learned score changed the first command on 43 of 322 V52 searches, spanning 37 layouts. Only nine of the 14 discordant pairs recorded a reranking that changed the first command. Even the common probe used separate RGB-D observations, with paired start coordinates up to 0.078 mm apart. A change in trial outcome cannot be assigned to reranking alone.

Across 275 V52 target pushes in 106 layouts, every selected target push registered a hand impulse on the target. Holding each executed command fixed yields the following comparison.

| Error on the next settled target pose | Before correction | After correction | Reduction and paired 95% interval |
|---|---:|---:|---:|
| XY | 3.849 mm | 3.730 mm | +0.119 [−0.018, +0.249] mm |
| SO(3) | 6.261° | 6.506° | −0.245 [−0.633, +0.117]° |
| SO(3) on 196 pushes with 2+ onsets | 5.878° | 6.040° | −0.161 [−0.548, +0.216]° |

The XY estimate improved slightly on average while the rotation estimate worsened. All three intervals include zero. Across the policies' own consecutive-contact pushes, average SO(3) error was 4.326° on 152 pushes for V46 and 4.294° on 143 for V52. Those samples include different executed commands.

| Measured target contact onsets | Predicted 0 | Predicted 1 | Predicted 2+ |
|---|---:|---:|---:|
| 0 | 13 | 1 | 27 |
| 1 | 5 | 0 | 33 |
| 2+ | 10 | 1 | 185 |

Accuracy was 72.0%, close to 71.3% from always predicting 2+. Balanced accuracy was 42.0% and the multiclass Brier score was 0.389. The classifier missed all 38 single-onset cases. Future versions should check per-class recall before allowing the predicted event distribution to influence action choice.

### Separate ablations

| Controller | Passes | Breaches | Search P95 | Exact paired p against full |
|---|---:|---:|---:|---:|
| Fixed event prior | 5/8 | 2 | 94.61 ms | 0.25 |
| No yaw correction | 4/8 | 2 | 103.18 ms | 0.50 |
| No training replay | 3/8 | 2 | 102.96 ms | 1.00 |
| V52 full | 2/8 | 2 | 91.19 ms | — |

Each ablation passed both layouts that the full policy passed. Eight layouts give limited evidence for ranking these changes. They motivate a larger fixed-prior comparison on a fresh test set.

## Evaluation design

The primary comparison gives a frozen V46 controller and V52 the same initial object poses, material settings and goal. Each uses at most five pushes including the initial probe. A joint pass requires a final target XY error of at most 10 mm **and** displacement of both neighbors from their own settled reset centers of at most 20 mm throughout the 240 Hz trace. An excursion during approach, execution, lift, parking or settling fails the trial even if the object returns. Early stops and lost poses stay in the denominator. The targets are **at least 60 passes on 108 primary layouts** (at least 55%) and a **pooled online search P95 below 120 ms**.

| Block | Low / high friction seeds | Layouts per group | Execution order on each reset | Trials |
|---|---|---:|---|---:|
| Primary | 52062 / 52063 | 54 | `v46`, `full` | 216 |
| Exploratory ablations | 52072 / 52073 | 4 | `noevent`, `norotation`, `noreplay`, `full` | 32 |

The schedule checks 684 distinct combinations of initial XY centers and goal, rounded to seven decimals in meters, across the recorded protocol families from V38 through V52. This covers V50 exploration and validation. The primary and ablation blocks test new arrangements of the [same shape family](../spatial_lab/robot.py). Reusing geometry limits claims about transfer to new objects.

V52 starts with V46's physics-reviewed queues and keeps its five material hypotheses and neighbor veto. For a target push the [learned response model](../continual_lab/response.py) corrects world XY and yaw, shifts the nominal future path and changes its score. The controller executes the first command and replans after the next observation. A new winning queue can retain the same first command. The replay checks both decisions separately. The ablations replace event probabilities with the training prior, suppress yaw correction or use the model fitted without historical replay, respectively. All retain the [adaptive visual feedback rule](../passage_lab/servo.py).

## Reading the diagnostics

* **Same-action prediction** compares the original and corrected forecasts for each selected V52 target push with the next settled simulator state. This holds the choice of action fixed. It includes pushes with no measured arm contact on the target. The errors are XY distance in millimeters and SO(3) geodesic angle in degrees, invariant to quaternion sign. A world yaw correction cannot directly repair roll or pitch. The arm can adjust during execution, so these are one-step forecasts in a feedback loop.
* **Events** count onsets separately for each target-neighbor impulse channel above 10⁻⁷ N·s. An active channel at the first sample counts once. Simultaneous onsets with both neighbors count twice. Classification uses 0, 1 and 2+ onsets. The multiclass Brier score is the average sum of squared probability errors across the three classes. The separate consecutive-contact diagnostic requires any inter-object contact on both the current and preceding push, including neighbor-neighbor contacts.
* **Failures** count any neighbor breach first. Among remaining goal misses, the analysis separates early stops, no reviewed hit, selection of a predicted miss despite a feasible forecasted hit, and a missed execution after a predicted hit. The final two categories use the last push when all five were executed. These labels describe recorded opportunities, without establishing what an alternative action would have achieved.
* **Uncertainty** uses Wilson intervals for individual pass rates and a two-sided exact McNemar test on discordant pairs. Paired 95% intervals use 5,000 percentile bootstrap draws with seed 15137. Each draw resamples whole layouts within each friction group, retaining both runs and their variable numbers of pushes. A positive reduction means lower error or latency. An empty denominator in any draw suppresses that interval. The small ablation comparisons are exploratory and unadjusted.
* **Timing** covers online candidate generation, verification, inference, reranking and decision record construction. The primary latency series includes post-probe searches that reject every candidate. The all-call series adds probes and pre-search returns. Both exclude model loading, warmup, image capture, visual feedback and arm motion. A call at 120 ms misses the strict deadline. Machine load and fixed controller order can affect timing.

## Audit coverage

The [sensor replay](../reference/continual/scores/replay.json) reproduced **1,112 planner decisions** and **1,924 visual updates** across 248 trials, 974 pushes and 612,163 measured physics ticks. The independent score rerun reproduced the same summary. At settled decision frames all 3,666 object poses registered. During motion, 1,375 of the 1,924 updates returned a valid target pose. Reproducing a feedback request includes reconstructing the controller's behavior when it lost sight of a part.

The online model's solver counters in the [combined summary](../reference/continual/scores/summary.json) include four unconverged steps and one fallback. These are internal model diagnostics. All recorded executions remain in the reported physical outcomes.

## Reproduce the audit

For a quick check, Python 3.10+ with its standard library can recompute the pass labels, paired counts, exact test, search P95, event confusion matrices, prediction means and replay totals from the saved score tables. The optional CSV contains one row per primary layout. The destination must be new.

```powershell
python -m continual_lab.score_report reference/continual
python -m continual_lab.score_report reference/continual --csv v52-pairs.csv
```

The full checks require the original recordings, frozen checkpoints, numerical dependencies and native verifier. Run from the repository root. The score audit validates the capture hashes, reset schedule, physical readback, nine joint traces, tool motion, contact impulses, every decision and the RGB-D registration. The replay reconstructs each plan and visual feedback request from recorded observations and the previous hand impulse. It checks the original telemetry separately. Replaying saved input cannot reproduce wall-clock timing or rerun contact physics.

```powershell
python -m unittest discover -s tests -p 'test_continual_score*.py'
python -m continual_lab.score reference/continual
python -m continual_lab.score_replay reference/continual
python -m continual_lab.score_figure reference/continual
```

To check one completed pair, append `--block paired --split low --case 0` to the replay command. For fresh captures, use a separate root with both blocks and friction splits. Run the score and replay commands in order with `--publish` once each to create new tables. Both refuse to overwrite existing results.
