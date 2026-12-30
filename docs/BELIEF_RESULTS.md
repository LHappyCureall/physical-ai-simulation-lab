# V149–V152 · More accurate observations, fewer successful pushes

[Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html) · [Films](BELIEF_VIDEO.md) · [Protocol and reproduction](BELIEF_CONTROL.md) · [Summary](../reference/belief/scores/summary.json) · [Offline review](../examples/v152-review.zip)

V152 passed **67 of 108** independent layouts, seven fewer than the matched V148 comparator. The clearest improvement was in visible-object position estimation. Pooled planning P95 was under 80 ms. The new predictor did not reduce mean four-step rotation error. **V46 remains the default** under the [frozen promotion rules](../reference/belief/promotion.json).

## What changed

* [V149](BELIEF_VISION.md) measures RGB-D error at repeated physical states and filters visible poses recursively through the push and lift.
* [V150](BELIEF_SPIN.md) replays rare rotation sequences in training and models three possible signs of peak angular momentum.
* [V151](BELIEF_JOINT.md) predicts remaining travel and chooses forward and sideways changes together, subject to visibility, displacement and brake checks.
* [V152](BELIEF_POLICY.md) learns from two executed alternatives on 24 reconstructed historical starts, with 20 pairs for optimization and four for a held-out check. It adds a bounded, uncertainty-dependent contact cost to the Franka controller.

## Independent closed-loop test

We regenerated the shared probe before each continuation in Isaac Sim 6.2.0-rc.14. Every pair used identical probe states, joint targets, contact history and initial observations. The two controllers then received independent RGB-D feedback. The benchmark uses new arrangements of known shapes and four friction and lane conditions. It does not test hardware transfer.

Success requires a final target error of at most 10 mm and peak displacement at most 20 mm for each neighbor throughout the episode, including retreat, lift and settling. Each scene contributed 27 pairs. The comparator is a fresh run of V148 on these same starts. Its score on the earlier V148 layouts is a separate measurement.

| Scene | V148 passes | V152 passes | Breaches, V148 → V152 | Planning P95 in ms, V148 → V152 |
|---|---:|---:|---:|---:|
| Low | 23 | 23 | 1 → 2 | 80.33 → 73.48 |
| High | 16 | 12 | 1 → 1 | 69.05 → 68.34 |
| West | 18 | 17 | 4 → 5 | 75.76 → 72.67 |
| East | 17 | 15 | 2 → 4 | 67.08 → 72.57 |
| Overall | 74/108 (68.52%) | 67/108 (62.04%) | 8 → 12 | 73.63 → 72.14 |

Of the [108 pairs](../reference/belief/scores/paired.json), both passed 66 and both failed 33. The candidate gained one pass and lost eight. The paired bootstrap interval for the difference of −6.48 percentage points was −12.04 to −1.85 points at 95%. This interval describes variation over sampled layouts. It does not model retraining or repeated camera noise on the same layout.

### Where the trajectories separated

[Inspect all nine changed outcomes](../reference/belief/scores/changes.json). The first nominal difference compares planned push coordinates and duration. Feedback during the preceding command can already have changed the physical state. An earlier difference alone cannot identify a cause.

| Layout | V148 → V152 goal error (mm) | First different push | New joint correction | Outcome for V152 |
|---|---:|---:|---|---|
| [Low 021](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=gain#film) | 12.75 → 7.52 | 3 | Push 3 | Pass |
| [Low 014](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?film=loss#film) | 9.84 → 30.51 | 3 | None | Breach |
| High 001 | 3.40 → 11.42 | 3 | Push 3 | Short |
| High 006 | 6.80 → 10.83 | 3 | None | Lateral |
| High 008 | 9.43 → 14.84 | 2 | None | Lateral |
| High 022 | 9.82 → 15.88 | 3 | None | Breach |
| West 017 | 4.98 → 12.99 | 2 | None | Breach |
| East 012 | 6.61 → 13.50 | 3 | None | Short |
| East 018 | 9.74 → 11.53 | 3 | Push 2 | Lateral |

V152 failed 41 times. Twelve trials crossed the neighbor limit. Among those that stayed inside it, 19 misses were predominantly lateral and ten were short. No miss was predominantly an overshoot. The new actuator correction fired on 62 strokes, with 87 individual updates and 43 simultaneous changes on both axes. Six of the eight regressions had no such correction.

Removing the learned return during same-state repricing changed the preferred command in nine of 296 reviewed searches. Removing the additional risk fee changed two. High 008 and West 017 both changed at the second push when repriced without the learned return. They are priorities for new branch experiments. A repricing calculation keeps the shortlist and state fixed. It does not tell us whether an unexecuted alternative would have succeeded.

### Timing

| Planning call | V148 P95 (ms) | V152 P95 (ms) | V152 calls |
|---|---:|---:|---:|
| Probe | 42.50 | 41.39 | 108 |
| Second | 77.80 | 81.76 | 108 |
| Third | 76.92 | 69.58 | 108 |
| Fourth | 71.82 | 68.34 | 88 |
| Fifth | 67.86 | 64.93 | 60 |

The pooled P95 includes all 472 V152 calls and 480 V148 calls, including stops. Seven of the nine V152 calls at or above 80 ms occurred at the second decision. That search retains all five material hypotheses. Timing includes the approach check and forward kinematics. Camera processing, rendering, servo updates, simulator reconstruction and execution are separate.

## Estimation and open-loop prediction

The [sensing audit](../reference/belief/scores/sensing.json) compares estimates from the same visible object rows in the full controller's independent trials. Missing rows never enter the error denominator.

| Phase | Visible | Missing | Raw → filtered mean XY (mm) | Raw → filtered P95 (mm) |
|---|---:|---:|---:|---:|
| Descent | 874 | 20 | 0.235 → 0.058 | 0.669 → 0.215 |
| Push and lift | 6,557 | 1,816 | 0.262 → 0.108 | 0.657 → 0.295 |

The filter left four servo position errors above 2 mm and three orientation errors above 30°. Average servo orientation error increased from 0.1774° to 0.1778°. There were 540 visible measurements outside twice the reported position uncertainty. These estimates do not provide a safety guarantee.

![Matched angular errors by horizon, scene and individual sequence](../reference/belief/spin.png)

Both predictors received the same starting observation and the same commands actually issued by V152. No new camera measurement entered a forecast. A four-step sequence requires all four post-probe pushes to have been executed. Shorter trials contribute to shorter horizons only.

| Horizon | Eligible windows | V148 mean | V150 mean | V150 under 10° |
|---|---:|---:|---:|---:|
| 1 | 296 | 5.95° | 5.88° | 242 |
| 2 | 188 | 8.48° | 8.39° | 140 |
| 3 | 100 | 10.97° | 11.11° | 67 |
| 4 | 40 | 14.51° | 14.77° | 24 |

The four-step median was 8.86° and P95 was 42.26°. The 95% bootstrap interval for the mean was 10.41° to 19.61°. The interval for improvement over V148 was −0.79° to +0.23°. Five [errors above 30°](../reference/belief/scores/tails.json) contributed 39.9% of the summed error. The new predictor assigned 6.17 expected severe events in total, yet gave only 6.85% risk to [East 015](https://lhappycureall.github.io/physical-ai-simulation-lab/belief.html?layout=east-15&push=2#trials), which reached 60.57°. Its target tilted by less than 0.1° throughout. This was a yaw failure. [Full forecasts](../reference/belief/rollout.json) and [momentum diagnostics](../reference/belief/uncertainty.json) retain each evaluation horizon.

## Ablations and promotion

On 12 separate qualification layouts, both versions passed ten with zero breaches. Planning P95 was 78.00 ms for V148 and 84.95 ms for V152. The independent and control panels ran as scheduled with all weights and thresholds unchanged.

| Variant on 12 additional layouts | Passes | Breaches | Planning P95 (ms) |
|---|---:|---:|---:|
| Full | 7 | 0 | 66.45 |
| Full repeat | 8 | 0 | 66.55 |
| Raw feedback without filter risk inputs | 8 | 0 | 64.79 |
| No joint correction | 7 | 0 | 66.71 |
| Restore V148 returns | 8 | 1 | 87.29 |
| No added risk fee | 8 | 0 | 70.77 |
| Restore V148 angular model | 7 | 0 | 65.73 |

The [84 control runs](../reference/belief/scores/ablate.json) disagree on the outcome of only two layouts. High 001 in this control panel also flips on the identical-policy repeat. It is a different start from High 001 in the independent panel. The repeated policy agreed on 11 of 12 outcomes, with no byte-identical physical trajectories. A difference in images preceded or coincided with the first command discrepancy in all 12 [repeat comparisons](../reference/belief/scores/twins.json). One extra success in a variant is therefore weak evidence for a component effect.

Promotion failed the qualification latency, exact closed-loop repeat, joint success, drift and four-step rotation checks. Only the pooled independent latency goal was met. The next experiment should separate second-push value changes from feedback changes on matched training branches, stratify by angular reversal and friction, and repeat each sensor condition. Keep this panel archived and draw independent layouts for confirmation.

## What the replay verifies

The [native sensor replay](../reference/belief/scores/replay.json) matched all 324 recorded qualification, test and control executions. It checked 1,434 planning decisions, 919 preflight updates and 8,530 servo updates on traces covering 780,343 physics ticks. This test reuses recorded pixels. In contrast, generating new images during a new physical run produced the repeat differences above. A standalone interpreter stopped on a different candidate index for two identical command queues. [The protocol](BELIEF_CONTROL.md) documents the discrepancy and the original Isaac Sim environment that reproduced the logged index.

## Recount without Isaac Sim

Download [v152-review.zip](../examples/v152-review.zip) and run it with Python. The archive includes a portable table and uses only the standard library. It recomputes scores and timing from the stored endpoints, displacement extrema and planning calls. For raw 240 Hz checks and native CUDA replay use the [full protocol](BELIEF_CONTROL.md).

```sh
python examples/v152-review.zip
python examples/v152-review.zip --csv results.csv
```
