# V160 · Did learning improve the third push?

[Films](CHOICE_VIDEO.md) · [Interactive comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#impact) · [All 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html#trials) · [Run the study](CHOICE_CONTROL.md) · [Offline review](../examples/v160-review.zip)

**The learned return changed four third-push commands. All four matched replays kept the same pass or fail result when we disabled the update.** The V160 challenger passed 71/108 independent layouts against 73/108 for V148. Planning P95 met the 80 ms budget. Four-step orientation accuracy and task success missed their targets. No scene adopted V160.

[![Two controllers executing different contacts on High 019 in Isaac Sim](../reference/choice/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?film=joint#film)

## Independent test

The simulated Franka can use five pushes including a shared probe. The target must finish within 10 mm of its goal. Each neighbor must remain within 20 mm of its own starting point at every 240 Hz sample, from approach through lift. The [protocol](CHOICE_CONTROL.md) uses a new generator seed in each scene, matched physical starts and alternating order. Both controllers ran in all 108 layouts. The [freeze](../reference/choice/freeze.json) precedes qualification. There was no training on these layouts.

| Scene | V148 passes | V160 passes | V160 gains / losses | Breaches, V148 → V160 | V160 P95 |
|---|---:|---:|---:|---:|---:|
| Low | 16/27 | 14/27 | 0 / 2 | 3 → 4 | 71.51 ms |
| High | 17/27 | 16/27 | 0 / 1 | 3 → 3 | 72.72 ms |
| West | 19/27 | 20/27 | 2 / 1 | 3 → 2 | 69.82 ms |
| East | 21/27 | 21/27 | 0 / 0 | 0 → 0 | 68.39 ms |
| **Overall** | **73/108 (67.59%)** | **71/108 (65.74%)** | **2 / 4** | **9 → 9** | **71.55 ms** |

The policies passed 69 layouts together and both missed 33. The paired change was −1.85 percentage points with a 95% bootstrap interval from −6.48 to +2.78 points, resampling complete pairs within scenes. V160 recorded nine neighbor breaches, 17 lateral misses, eight short pushes and three overshoots. Breaches take precedence when assigning a reason. See the [primary outcomes](../reference/choice/scores/paired.json) and [summaries](../reference/choice/scores/summary.json). In the [six changed outcomes](../reference/choice/scores/changes.json) the inherited field names `v156_goal_mm` and `v156_peak_mm` refer to the current full arm, V160.

The V160 median planning time was 50.67 ms over 479 calls, seven of them at least 80 ms. V148 P95 was 69.53 ms over 474 calls. Planning includes approach decisions, kinematics and stops. It excludes rendering, registration, servo processing and arm motion.

| Decision | Probe | Second | Third | Fourth | Fifth |
|---|---:|---:|---:|---:|---:|
| V160 calls | 108 | 108 | 108 | 96 | 59 |
| V160 P95, ms | 40.79 | 74.71 | 75.21 | 70.34 | 66.78 |
| V148 P95, ms | 39.28 | 76.15 | 74.50 | 65.83 | 64.99 |

## From historical branches to actual commands

[V157](CHOICE_BRANCHES.md) collected 174 executions from 71 unique V156 histories. The approach veto replaced one intended command. We retained 70 valid primary pairs and 16 repeated pairs. A different third push recovered four tasks and lost five among the 70. The 32 repeated actions all retained their pass flags.

[V158](CHOICE_RETURNS.md) fit 64 actors in three cumulative rounds using observed multi-step returns. The adaptive margin uses bootstrap disagreement, the density of similar states and observed variability across repeated executions. The final actor passed 11 versus 10 of the 16 unique historical holdout layouts, entirely due to East 021. On the calibration targets its mean return fell. Each round failed the retention check. We evaluated the new weights as a research challenger.

Among 97 decisions with valid third-push proposals, learning changed the cost of 141 of 336 commands. The first choice changed four times. Each reached the arm. We physically reconstructed both preceding pushes, changed only the return term and ran the rest of the episode again. [These four comparisons](../reference/choice/scores/impact.json) use the V160 controller in both arms. They isolate a different question from the primary comparison against V148.

| Third-push state | Command separation | Final goal error, no update → learned | Peak drift, no update → learned | Both outcomes |
|---|---:|---:|---:|---|
| Low 010 | 9.32 mm | 8.41 → 8.34 mm | 16.22 → 16.24 mm | Pass |
| Low 016 | 3.86 mm | 9.98 → 9.06 mm | 16.70 → 16.85 mm | Pass |
| High 019 | 43.83 mm | 12.03 → 11.14 mm | 16.97 → 16.16 mm | Miss |
| West 022 | 33.34 mm | 11.44 → 14.55 mm | 19.60 → 17.63 mm | Miss |

Separation measures the norm of the difference in four planar start and end coordinates. On High 019 the original V148 execution passed. The new controller missed even when we removed learned credit. Attributing the primary regression solely to learning would overstate the evidence. The other five changed primary results occurred without a change in the local third-push ranking from this term.

## Direct policy experiment

After the qualification pairs showed no ranking changes, we registered a separate [direct selection test](../choice_lab/direct.py) before scoring the primary trials. At the third decision the actor compares the no-update winner with the most separated eligible same-target contact. The actor proposed a switch in 16 of 79 eligible states. All 16 switches and controls were physically executed from their matched histories.

Both arms passed **11/16**. The direct policy recovered West 022, reducing terminal error from 11.33 to 2.42 mm. It lost [High 023](https://lhappycureall.github.io/physical-ai-simulation-lab/choice.html?method=direct&replay=high-23#impact), where the target error grew from 9.30 to 21.84 mm and neighbor drift rose from 11.59 to 32.48 mm. Across these 16 selected comparisons, the direct policy increased average terminal error from 10.61 to 11.65 mm and added one breach. These cases overlap the main layouts and do not estimate the overall success rate. [Direct replay records](../reference/choice/scores/direct.json) include all decisions that switched.

The supplement's initial calibration scan used an invalid quaternion. We discarded the preliminary captures, corrected the [initialization](../reference/choice/supplement-correction.json), and ran all 16 comparisons from scratch. The primary panel and the four cost comparisons already had correct scan initialization.

We then [repeated the two discordant cases](../reference/choice/scores/confirm.json) three times, reversing treatment order each time. Including the original trial, **High 023 breached the limit on 4/4 direct-policy trials** with peak drift of 32.48–32.80 mm. The no-update arm passed 4/4. At West 022 both arms passed all three additional trials, so the initial success advantage did not recur. Every assigned third command was retained. The evidence for a specific safety regression is stronger than the evidence for a repeatable gain. These post-hoc repetitions are diagnostic and do not change the 11/16 counts.

## Sensor feedback and orientation

The [sensor audit](../reference/choice/scores/sensing.json) uses 2,762 motion feedback frames. Across 6,479 visible object observations, filtering reduced mean XY error from 0.279 to 0.112 mm and P95 from 0.664 to 0.279 mm. The filter recorded 1,807 missing observations. Seven visible errors still exceeded 2 mm. Measured RMS error was 0.466 mm versus RMS predicted uncertainty of 0.149 mm.

The controller selected the guard 1,832 times, the damped mode 256 times and the normal joint mode 674 times. There were 27 damped and 74 normal joint requests across 63 strokes. The independent controller can brake even when optional corrections are disabled.

[V159](CHOICE_SPIN.md) predicts angular motion using a history of RGB-D poses and measured tool impulses. We compared V155 and V159 on the **same V160 commands**, starting after the probe. Each forecast uses only the observations before its first action. Shorter windows can overlap. The four-step comparison covers the 33 layouts where four further actions executed.

| Horizon | Windows | V155 mean | V159 without new visual state | V159 mean | Reversal Brier, V155 → V159 |
|---|---:|---:|---:|---:|---:|
| 1 | 296 | 6.11° | 6.07° | 6.09° | 0.1502 → 0.1495 |
| 2 | 188 | 7.94° | 8.16° | 8.12° | 0.1723 → 0.1750 |
| 3 | 92 | 8.53° | 8.49° | 8.49° | 0.1572 → 0.1673 |
| 4 | 33 | 11.41° | 11.45° | **11.47°** | 0.0896 → 0.0898 |

The [four-step error](../reference/choice/rollout.json) had median 7.34°, P95 42.95° and mean 11.47° with 95% interval 7.47°–16.09°. The mean improvement interval relative to V155 ran from −0.82° to +0.65°. Twenty-two sequences ended below 10°. [Three errors over 30°](../reference/choice/scores/tails.json) accounted for 35.4% of total error. V159 predicted 4.08 such cases in expectation. Only two final pushes had a momentum reversal.

A separate [visual restart](../reference/choice/uncertainty.json) after push three reduced the **remaining two-step** mean to 3.12° on these same 33 layouts. That shorter prediction uses two additional executed pushes as observations. It cannot count toward the four-step target.

![Rotation error, visual updates and reversal estimates](../reference/choice/spin.png)

## Ablations and adoption

All eight variants passed the same eight of 12 additional layouts with no breaches. Each scene contributed three layouts. The [ablation panel](../reference/choice/scores/ablate.json) offers little evidence to rank these variants by success.

| Variant | P95 |
|---|---:|
| Full V160 | 65.69 ms |
| Full repeat | 65.53 ms |
| V156 | 68.14 ms |
| Fixed confidence margin | 69.42 ms |
| Fixed joint servo mode | 68.66 ms |
| V148 continuation cost | 68.53 ms |
| Zero confidence margin | 66.08 ms |
| V155 rotation | 66.43 ms |

No repeat reproduced all images, commands or motion samples exactly. In [all 12 repeats](../reference/choice/scores/twins.json), sensor pixels diverged at or before the first command difference, before physical divergence. Median target endpoint separation was 2.26 mm and the largest was 18.19 mm. A small distance improvement in one replay can be within this variability.

The [qualification panel](../reference/choice/eligibility.json) produced the same 17/24 passes for each controller with no breaches. No family gained a pass or reduced breaches. The retention check also failed. The [selected stream](../reference/choice/scores/routes.json) therefore stayed on V148 for every primary layout. V148 passed seven of 12 further single-controller checks, with no breaches. There was no rollback event. The [permanent default](../reference/choice/promotion.json) remains V46.

The [CUDA replay](../reference/choice/scores/replay.json) verified 1,646 decisions, 1,023 approach checks and 9,603 servo updates from 372 official episodes. These include 1,388 pushes and 876,291 physics ticks. This checks reproducibility given the same recorded observations. The physical branches and supplemental action experiments are audited separately.

These are Isaac Sim 6.2.0-rc.14 experiments with known tabletop pieces and calibrated RGB-D cameras. There is no hardware validation. The next study should repeat the few changed contacts across independent camera realizations and learn which alternatives improve the probability of crossing both task limits.

[Download the standalone review](../examples/v160-review.zip) and run `python -I -S v160-review.zip --csv paired.csv` to recount the primary trials without Isaac Sim. For raw replays, see [the reproduction guide](CHOICE_CONTROL.md).
