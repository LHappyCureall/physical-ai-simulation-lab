# V156 · When should Franka switch back?

[Watch the comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=joint#film) · [Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#trials) · [Protocols and commands](STEADY_CONTROL.md) · [All recordings](STEADY_VIDEO.md) · [Portable review](../examples/v156-review.zip)

**We kept the earlier controller in every scene.** V156 gained five tasks and lost nine against V148. It passed 64 of 108 new layouts with planning P95 of 72.54 ms. The largest gap between training and control was on push three. Two historical failures were recoverable with a different third push, yet the learned return changed none of the 312 safe third-push candidate values in the independent trials.

[![Recorded comparison of the Franka controllers on High 022](../reference/steady/film-joint.png)](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html?film=joint#film)

## What ran in Isaac Sim

A simulated Franka has five pushes, including a shared probing stroke. The target center must end within 10 mm of the goal in the tabletop plane. Each neighbor must stay within 20 mm of its own starting position at every 240 Hz sample, including descent, pushing, withdrawal and lifting. A stop consumes planning time even when there is no further contact. These are four families of known objects in new arrangements with calibrated RGB-D cameras. No real robot was involved.

We [froze the controller and scoring rules](../reference/steady/freeze.json) before running 24 qualification pairs, 108 independent pairs, 12 additional layouts with eight variants and 12 single-controller trials. These 372 executions use Isaac Sim 6.2.0-rc.14 with PhysX. Both policies in a pair receive the same probe history. Their order alternates within a scene. They receive fresh images as they move. The 48 training-branch executions and six additional rollback trials use historical starts and never enter the scores.

## Independent outcomes

| Scene | V148 passes | V156 passes | Gained / lost | Neighbor breaches, V148 → V156 | V156 P95 |
|---|---:|---:|---:|---:|---:|
| Low | 12/27 | 11/27 | 0 / 1 | 2 → 4 | 78.05 ms |
| High | 18/27 | 16/27 | 1 / 3 | 0 → 1 | 72.34 ms |
| West | 15/27 | 16/27 | 4 / 3 | 4 → 3 | 69.45 ms |
| East | 23/27 | 21/27 | 0 / 2 | 0 → 0 | 68.06 ms |
| **All** | **68/108 (62.96%)** | **64/108 (59.26%)** | **5 / 9** | **6 → 8** | **72.54 ms** |

Both passed 59 layouts and both missed 35. The success-rate difference was −3.70 percentage points. Resampling entire pairs within scene gives a 95% interval from −10.19 to +2.78 points. These trials do not establish a population-level improvement or a clear population-level loss. The frozen success threshold was 82 passes. V156 recorded 22 lateral misses, 14 short pushes and 8 neighbor breaches, assigning breaches first.

Across 478 V156 planning calls, the median was 49.35 ms and 12 calls reached or exceeded 80 ms. P95 by decision was 38.97, 77.44, 78.10, 66.26 and 66.78 ms. V148 P95 was 73.33 ms over 474 calls. These times cover planning, approach decisions, forward kinematics and stops. They exclude camera rendering, pose estimation, servo feedback and motion. See the [paired outcomes](../reference/steady/scores/paired.json) and [summary](../reference/steady/scores/summary.json).

## Where did self-learning change the decision?

[High-friction replay](STEADY_BRANCHES.md) verified 24 matched pairs from 17 V152 layouts. The alternate second push gained one pass and lost one. The alternate third push recovered High 001 and 008. We used 18 pairs for fitting and held out six decisions from three other layouts. The conservative rule switched three training choices, moving from eight to nine passes. It switched no held-out choices, leaving two passes out of six. These are offline branch comparisons.

The table follows [the learned value through the live shortlist](../reference/steady/scores/credit.json). Counts at the left refer to commands. The last two columns describe decisions.

| Push | Unblocked | Multiple target options | Cleared margin | Changed value | Changed cost | Initial choice changed | Issued with updated value |
|---|---:|---:|---:|---:|---:|---:|---:|
| Second | 361 | 321 | 50 | 43 | 41 | 0 | 14/108 |
| Third | 312 | 260 | 0 | 0 | 0 | 0 | 0/89 |

For High alone, the second push had 13 cost changes among 106 valid candidates. All 59 supported third-push candidates fell inside the uncertainty margin. The [supplementary comparison](../tools/steady_credit.py) replaces just the continuation cost with the V148 cost while keeping the same states, candidates and other charges. The adaptive risk fee changed one initial proposal across 301 reviews, on West 005. Selection before descent can differ from the issued command.

In [13 of the 14 changed outcomes](../reference/steady/scores/changes.json), the first difference in nominal commands or stops came on push three. In the remaining case it came on push four. Servo corrections and live measurements can diverge earlier. High 007 ended with 46.61 mm of goal error after a V148 endpoint error of 4.52 mm. High 011 improved from 11.71 to 2.91 mm. These observations locate divergences without attributing the outcome to a single module.

## Qualification and failure rollback

In qualification, V148 and V156 respectively passed 3 and 3 in Low, 2 and 3 in High, 5 and 3 in West, and 5 and 5 in East. High reduced breaches from two to one but missed the four-pass floor. West lost two passes. East showed no additional pass or safety gain. All scenes therefore started the test on V148. The [policy selected before each pair](../reference/steady/scores/routes.json) passed 68/108. A fresh single-controller check had four passes and one breach in 12 layouts. Those 12 have no matched comparator.

No official stream activated rollback. In a [separate forced-start drill](https://lhappycureall.github.io/physical-ai-simulation-lab/steady.html#drill) we deliberately put V156 in charge on historical High layouts. It passed 001, 006 and 008. On 022 a neighbor moved 25.95 mm, triggering the switch. The next two trials executed V148 and both missed. The [manifest](../reference/steady/drill/high/manifest.json) records the selected controller and the next state. This demonstrates a switch after failure. It does not estimate a recovery benefit.

## Vision and rotation

[Randomized RGB-D training](STEADY_VISION.md) used historical images. The primary panel used normal live rendering. On V156's 6,694 visible object observations from 2,849 servo frames, filtering reduced mean XY error from 0.272 to 0.116 mm and P95 from 0.658 to 0.304 mm. Another 1,853 observations were missing. Nine visible errors remained above 2 mm. RMS error was 0.474 mm versus RMS predicted uncertainty of 0.147 mm. The estimate remains overconfident in the tails. This comparison uses identical images before and after filtering. See the [vision audit](../reference/steady/scores/sensing.json).

We replayed the same post-probe commands of the full V156 controller with [V150 and V155](STEADY_SPIN.md). The forecasts start from a measured state and then roll forward without additional observations. Shorter windows may overlap. Four-step windows require all four subsequent pushes to have executed, so early stops are absent.

| Horizon | Windows | V150 mean rotation error | V155 mean rotation error | Reversal Brier, V150 → V155 |
|---|---:|---:|---:|---:|
| 1 | 301 | 6.06° | 5.99° | 0.1505 → 0.1489 |
| 2 | 193 | 8.69° | 8.81° | 0.1671 → 0.1649 |
| 3 | 104 | 13.04° | 13.53° | 0.1796 → 0.1735 |
| 4 | 39 | 14.88° | **15.01°** | 0.1045 → 0.1009 |

The [four-step mean](../reference/steady/rollout.json) has a 95% interval of 10.89° to 19.68°. Its median was 9.49°, P95 was 41.73°, and 20 of 39 were below 10°. [Seven errors over 30°](../reference/steady/scores/tails.json) accounted for 48.8% of total error, compared with 6.11 expected events. Four final pushes had a within-push momentum reversal. Their average error decreased from 24.17° to 22.98°. The reversal Brier improvement interval includes zero at four steps.

On the same 39 cases, restarting the forecast after push three reduced the remaining two-step error to 5.47°. This [visual refresh comparison](../reference/steady/uncertainty.json) shortens the horizon. The four-step target remains unmet.

![V156 rotation errors and reversal diagnostics](../reference/steady/spin.png)

## Matched ablations and repeatability

| Controller | Passes | Breaches | Planning P95 |
|---|---:|---:|---:|
| V156 | 10/12 | 2 | 67.22 ms |
| V156 repeat | 10/12 | 2 | 61.50 ms |
| Earlier V152 | 8/12 | 4 | 63.49 ms |
| V149 visual estimate | 9/12 | 3 | 67.56 ms |
| No joint correction | 10/12 | 2 | 66.26 ms |
| V148 continuation cost | 10/12 | 2 | 64.74 ms |
| Relaxed update safeguards | 9/12 | 3 | 65.98 ms |
| V150 rotation | 10/12 | 2 | 65.94 ms |

[These controls](../reference/steady/scores/ablate.json) use just three new layouts per scene. Relaxing multiple safeguards together produced one fewer pass. Restoring the original continuation cost changed no pass flags. With fresh rendering, all 12 [repeat outcomes](../reference/steady/scores/twins.json) agreed, yet none matched exactly on pixels, commands or physical trajectories. Image differences preceded or coincided with command differences before motion diverged in every repeat. Median endpoint separation was 0.76 mm and the largest was 8.48 mm. This matters when interpreting a one-case effect.

## Replay from the recorded observations

In Isaac Sim's Python environment, the [CUDA replay](../reference/steady/scores/replay.json) verified 1,606 decisions, 994 approach updates and 9,337 servo updates across all 372 official executions. These traces contain 1,355 pushes and 857,282 physics ticks. Reproducing a controller decision from its saved sensors differs from running the same controller again with a newly rendered stream.

## Release and next experiment

**V46 remains the permanent default.** Only the overall planning target passed among the three performance goals. See the [release decision](../reference/steady/promotion.json), [decision replay](../reference/steady/scores/replay.json) and [registered checks](../steady_lab/criteria.py). V148 is the experimental fallback. Preserving a prior policy prevented automatic adoption of this candidate.

The next training experiment should branch from more third-push starts near the decision boundary and repeat each branch under multiple camera realizations. Estimate how often an alternative improves return beyond the observed sensor variability before adjusting the margin. Freeze the next policy before testing on fresh layouts.

## Recount without Isaac Sim

Download the [standalone Python archive](../examples/v156-review.zip) and run the following command. It recalculates results from stored per-trial measurements without importing third-party packages. The full [reproduction guide](STEADY_CONTROL.md) covers raw traces, sensor replay, training and new simulation runs.

```sh
python -I -S v156-review.zip --csv paired.csv
```
