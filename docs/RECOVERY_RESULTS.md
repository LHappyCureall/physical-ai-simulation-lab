# V88 · Can Franka avoid an early collision and still reach the goal?

[Physical scoring](../recovery_lab/score.py) · [Sensor replay](../recovery_lab/score_replay.py) · [Four-step test](../recovery_lab/score_rollout.py) · [Offline recount](../recovery_lab/score_report.py)

## V88 met the planning budget and lost 14 net passes

V88 passed **52 of 108** new layouts (48.1%). It fell two passes short of 50% and eight short of 55%. V46 passed 66 (61.1%). Of the matched layouts, 47 passed under both controllers and 37 under neither. V88 gained five and lost 19. The difference was **−13.0 percentage points** (paired 95% interval −21.3 to −4.6, exact two-sided McNemar *p* = 0.0066). V46 remains the default for the [simulation launcher](../recovery_deploy.py).

[Paired data](../reference/recovery/scores/paired.json) · [Summary](../reference/recovery/scores/summary.json) · [Offline inspector](../reference/recovery/inspect.html) · [Controller design](RECOVERY_CONTROL.md)

| Measure | V46 | V88 |
|---|---:|---:|
| Joint success, Wilson 95% interval | 61.1% [51.7, 69.8] | 48.1% [39.0, 57.5] |
| Exceeded the neighbor limit | 9 | 14 |
| Stopped early, safe but off goal | 6 | 5 |
| Used five strokes, safe but off goal | 27 | 37 |
| Planning calls | 479 | 476 |
| Median planning time | 42.70 ms | 55.93 ms |
| P95, bootstrap 95% interval | 92.67 ms [88.14, 96.57] | **87.57 ms [84.90, 89.91]** |
| Calls at or above 100 ms | 12 | 7 |
| Slowest call | 161.71 ms | 116.75 ms |

![Joint outcomes, four scene families, ablation results and online planning time](../reference/recovery/franka.png)

V88 lost passes in every family. The largest gap was in East with 6 passes against 12. Each controller ran 27 trials per family. These results compare two controllers on the same new layouts. Earlier version numbers in this repository used different layouts.

| Family | Passes V46 / V88 | Breaches V46 / V88 | Early stops off goal with no breach V46 / V88 | V88 P95 |
|---|---:|---:|---:|---:|
| Low | 21 / 18 | 2 / 3 | 0 / 2 | 86.74 ms |
| High | 18 / 16 | 3 / 3 | 2 / 2 | 86.34 ms |
| West | 15 / 12 | 1 / 4 | 4 / 0 | 84.87 ms |
| East | 12 / 6 | 3 / 4 | 0 / 1 | 91.20 ms |

### Push two and early stops

Both arms executed 105 second pushes without a prior breach. **V88 crossed the 20 mm limit on six, V46 on five.** All six V88 crossings happened during the push. V46 had three during the push and two during lift. Across all five strokes, four of V88's 14 first breaches occurred during lift. Ending the monitor when the paddle stops pushing would miss those events at their onset.

| Second-push risk on executed commands | V46, scored offline | V88 |
|---|---:|---:|
| Mean predicted risk | 4.62% | 5.39% |
| Measured breach rate | 4.76% | 5.71% |
| Brier score | 0.0440 | 0.0522 |
| Warnings at 0.20 or higher | 0 | 1 |
| Breaches detected | 0 / 5 | 0 / 6 |

Average predictions were close to the observed event rates. Yet the only warning on V88's executed second pushes was a false alarm. All six breaches fell below 0.20. The continuous risk penalty can still change a ranking below this reporting threshold. These measurements say nothing about the actual outcomes of discarded proposals.

![First neighbor limit crossings by stroke and safe early stops](../reference/recovery/drift.png)

All five V88 early stops that missed without a breach lacked a verified trajectory within the drift limit. Three stopped after the probe, one after push two and one after push three. The [second-search experiment](RECOVERY_CONTROL.md#a-second-search-after-a-stop) examines a separate intervention after a stop. It cannot change these outcomes.

Among the 19 layouts where V46 succeeded and V88 failed, ten stayed safe but missed after five strokes, six breached the limit and three stopped early. V88 had 42 successes through push four, compared with 53 for V46. Of 49 V88 layouts that reached the final decision still safe and off goal, **all 49 had an executable fifth push and only 10 recovered**. Only nine of those 49 searches produced a reviewed plan predicted to finish within 10 mm. All nine succeeded. One of the other 40 succeeded. V46 issued 43 commands on 44 pending layouts and recovered 13. The two controllers reached different states by push four. This suggests testing whether a better estimate of the attainable final displacement can improve push four.

### What changed the arm's next command?

V88 recorded 315 post-probe searches including stops and issued 310 commands. The [offline inspector](../reference/recovery/inspect.html) filters layouts by the terms that changed the selected command. Download and open it locally to step through the observed actions.

| Rescore on the same candidate set | Different planned sequence | Different first command | Affected layouts |
|---|---:|---:|---:|
| Remove second-push risk cost | 3 | 3 | 3 |
| Remove recovery cost | 17 | 17 | 16 |
| Remove learned policy and budget costs | 11 | 10 | 10 |
| Remove learned world update | 31 | 29 | 26 |
| Substitute V82 for V86 | 6 | 6 | 6 |

The second-push generator proposed 540 contacts. The chosen command matched one on 45 layouts. The recovery generator proposed 1,006 contacts over pushes three through five. A chosen command matched a recovery proposal 33 times across 27 layouts. The table changes ranking only, so it cannot estimate the value of adding those proposals. The independent trials below test how those changes affect task success.

### Independent ablations

The [12-layout ablation panel](../reference/recovery/scores/ablate.json) ran 60 closed-loop trials. Each variant started from the same layouts and received its own observations. Unlike the fixed-candidate comparison above, a change could affect subsequent proposals, physical contacts and observations.

| Controller | Passes / 12 | Breaches | First breach on push two | Safe early misses | P95 |
|---|---:|---:|---:|---:|---:|
| V88 | 3 | 2 | 1 | 1 | 89.38 ms |
| Remove new second-push proposals and risk costs | 5 | 1 | 1 | 0 | 96.12 ms |
| Remove learned world correction | 4 | 2 | 0 | 0 | 81.32 ms |
| Remove learned return and policy costs | 5 | 0 | 0 | 1 | 96.52 ms |
| Remove recovery proposals and cost | 5 | 1 | 0 | 2 | 87.81 ms |

All variants kept the physical drift checks. Every variant passed the same three layouts as V88. Each passed one or two additional layouts. Removing recovery caused one extra safe early miss yet improved the total pass count. A lower stop count alone can hide later failures. With at most two discordant layouts per comparison, this panel offers no clear evidence for which feature to keep.

### How much did the new rotation model help?

The [forecast replay](../reference/recovery/rollout.json) supplied V82 and [V86](RECOVERY_WORLD.md) with identical post-probe observations and the same executed commands. Fifty of the 108 V88 trials completed all four post-probe pushes. All 50 included repeated contact. On this subset the mean target rotation error fell from **10.45° to 10.17°**. The estimated reduction was **0.28°**, with a paired 95% interval of **−0.13° to +0.69°**. That interval includes zero. Both models had the same 8.65 mm mean target XY error at four steps.

| Pushes forecast from one observation | Windows | V82 | V86 | V82 minus V86, paired 95% interval |
|---|---:|---:|---:|---:|
| 1 | 50 | 7.36° | 7.41° | −0.05° [−0.35, +0.26] |
| 2 | 50 | 10.10° | 10.04° | +0.06° [−0.39, +0.50] |
| 3 | 50 | 10.77° | 10.50° | +0.27° [−0.17, +0.72] |
| 4 | 50 | 10.45° | 10.17° | +0.28° [−0.13, +0.69] |

The V86 four-step mean had a 95% interval of **7.16° to 13.91°**. Its median was 6.51° and P95 was 29.04°. Thirty windows stayed below 10° at the final horizon. The data met the coverage requirement, but both the pooled mean and the upper confidence limit exceeded 10°. V86 missed the stability target. West and East contributed 32 of the 50 windows and both had mean errors above 10°.

![Command changes by push and four-step errors by family for V82 and V86](../reference/recovery/ranking.png)

The following chart compares the **nominal solver** (10.30° after four steps) with V86. The left panel uses every available starting point. The right panel holds the same 50 layouts fixed. The nominal solver completed 40,800 forecast ticks with no fallback or unconverged step.

![Conditional SO(3) prediction with the nominal solver and V86](../reference/recovery/rollout.png)

## Study design

In Isaac Sim, a Franka Panda has at most five strokes, including its probe. The target center must finish within **10 mm** of the goal in XY. At every 240 Hz physics tick, each neighbor must stay within **20 mm** of its own settled starting center. The evaluation includes approach, descent, push, lift, park and settling. A later return inside the limit cannot undo a breach.

| Family | Target | Neighbor shapes | Target friction | Main seed | Ablation seed |
|---|---:|---|---:|---:|---:|
| Low | 99 | 2, 10 | 0.215 | 88062 | 88072 |
| High | 100 | 4, 54 | 0.465 | 88063 | 88073 |
| West | 101 | 9, 2 | 0.295 | 88064 | 88074 |
| East | 102 | 11, 4 | 0.395 | 88065 | 88075 |

The [schedule](../recovery_lab/robot.py) divides 108 primary layouts equally across four scene families. V46 runs first and V88 second. Each receives its own calibrated RGB-D observations and tactile impulse estimates. The system uses tabletop geometry, known tile sizes and color-based segmentation. The four target silhouettes differ from all 99 earlier shapes under both rotation and reflection. West and East rotate the neighbor configuration and goal by −0.13 and +0.13 radians about the target. Because silhouette, material and arrangement vary together, a difference between families does not isolate friction. A second set of 12 held-out layouts, three per family, tests five controller variants.

The planning timer includes the probe, proposal generation, GPU screening, physical verification, model inference, selection, rejections and early stops. It excludes model warmup, image acquisition, state estimation, visual servo updates and arm motion. The all-call P95 pools the measured times without discarding outliers. Fixed controller order and host load may affect the timing.

The 50% joint success target requires at least 54 of 108 passes. The 55% stretch target requires at least 60. Pass rates use Wilson intervals. The exact two-sided McNemar test uses discordant layouts. Paired 95% intervals use 5,000 percentile bootstrap samples with seed 15137. The sampling unit is the whole matched layout, stratified by family, so timing calls and overlapping prediction windows from one layout stay together.

### Qualification and promotion

The [frozen rules](../recovery_lab/criteria.py) require at least six qualification wins and a lead of two over V46, no additional breaches and planning P95 below 100 ms. Qualification has 12 distinct layouts with earlier V84 shapes, separate from the primary and ablation tests. [Both controllers passed five layouts and breached the limit in three](../reference/recovery/gate/results.json). V88's 79.48 ms P95 met the time requirement. The tied success count failed qualification. **V46 remains the default.**

The [selection rule](../recovery_lab/promotion.py) also requires the latest learning round to survive its retention check. In independent testing, V88 must win at least 54 layouts, outperform V46 in success count, keep breaches at or below V46, meet the timing target and pass the orientation stability test. All conditions must pass. No primary outcome enters fitting.

### What each diagnosis measures

- **First breach.** The scorer independently computes the first out-of-bounds sample. The producing command and phase belong to the transition ending at that sample. Each failed rollout contributes at most one crossing. The denominator at a stroke counts executed strokes with no earlier crossing.
- **Risk.** The second-push label includes every sample from the end of the probe through the end of the next stroke. The reference point remains the original settled reset. The same frozen V85 classifier scores both arms' chosen strokes. V46 never saw this classifier during execution. Brier score is mean squared probability error. Reliability bins have width 0.20. The reporting threshold is 0.20. The selected actions already reflect each controller's behavior.
- **Recovery.** A clean early stop means the planner stopped with the target still outside 10 mm and no neighbor over 20 mm. A recovery proposal counts as selected if a verified first command for the target matches it exactly. Other proposal sources can produce the same stroke. A match alone does not prove a prevented stop.
- **Command changes.** The [fixed-pool analysis](../recovery_lab/score_protocol.py) keeps the candidate list, eligibility mask and tie order fixed. It separately counts changes to the planned sequence, the immediate command and the contacted body. The 12-layout intervention test also allows proposal generation, observations and subsequent actions to change.
- **Four-step rotation.** Starting from the post-probe RGB-D frame, the replay supplies the four subsequent commands actually issued. The nominal contact solver and both learned models share those inputs. No later observations update the state. Later commands were chosen in a feedback loop, so the forecast measures conditional dynamics. Only layouts completing all four post-probe strokes contribute at horizon four. A repeated-contact window has at least two contact-bearing pushes. The stability requirement needs at least 30 complete windows and a 95% upper bound below 10° for the mean geodesic rotation error.

## Replay coverage

The [source manifest](../reference/recovery/scores/sources.json) covers 568 files. The [sensor replay](../reference/recovery/scores/replay.json) reproduced decisions across 216 primary executions and 60 ablation executions. The records contain 1,238 planning calls, 1,092 strokes, 686,365 physics ticks and 2,150 visual servo updates. The replay uses stored observations and measured hand impulses to reconstruct the planner's decisions. It does not rerun the simulator or measure latency again. The [reproduction guide](RECOVERY_REPRODUCE.md) describes new captures.

## What happened after a stop?

A [follow-up on the five premature stops](RECOVERY_CONTROL.md#a-second-search-after-a-stop) found four feasible retries. A single extra stroke converted none. Repeating those starts with live RGB-D control and any remaining pushes recovered Low 011 and Low 016. Neither run exceeded the drift budget. The added search took the combined P95 to 201.31 ms in this five-state diagnostic. These cases were selected after evaluation and are excluded from the primary and ablation results.

## Recheck the study

The first command works with standard Python 3.10 or newer. Add `--csv results.csv` to export the 108 paired rows to a new file. The full checks require the [analysis environment](../CONTRIBUTING.md), native verifier and CUDA to replay the recorded GPU path. To inspect one decision sequence, append `--block paired --split low --case 0 --mode full` to the sensor replay command.

```sh
python -m recovery_lab.score_report reference/recovery
python -m recovery_lab.score reference/recovery
python -m recovery_lab.score_replay reference/recovery
python -m recovery_lab.score_rollout reference/recovery
python -m unittest discover -s tests -p "test_recovery_score*.py"
```

On a fresh capture, first run the physical scorer, sensor replay and four-step forecast with `--publish` once per command. These writers refuse to replace existing evidence. Generate the figures and standalone inspector with `python -m recovery_lab.score_figure ROOT`. The standalone recount uses the published per-trial scores. The full scorer reopens the original trajectories, checks the scene scans and controller hashes, recomputes the threshold crossings and verifies the candidate rankings.
