# V52 · Can a contact forecast improve Franka placement?

[Scheduled layouts](../continual_lab/robot.py) · [Controller](../continual_lab/planner.py) · [Physical scoring](../continual_lab/score.py) · [Forecast audit](../continual_lab/score_events.py) · [RGB-D replay](../continual_lab/score_replay.py)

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
