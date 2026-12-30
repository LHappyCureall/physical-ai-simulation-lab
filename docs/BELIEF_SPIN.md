# V150 · Which way will the object spin?

[Forecast implementation](../belief_lab/spin.py) · [Replay training](../belief_lab/spin_fit.py) · [Data split](../reference/belief/world/calibration.json) · [Learning record](../reference/belief/world/fit.json)

A near-edge push can produce very different rotations under nearly identical starting conditions. [V148](REPEAT_SPIN.md) models the contact patch. V150 adds a distribution over the target's peak vertical angular momentum and predicts how each possible impulse changes the turn. The model can revise the expected yaw and the risk of a large orientation error independently.

## From a contact to a forecast

The model receives the RGB-D starting pose, completed pushes and impulses, the proposed commands, tile geometry, estimated physical properties and a nominal rollout. A 48-unit recurrent network processes 80 features per push. These include lever arms, motion across the paddle, proximity to a neighbor and the V148 predictions. Sharing the network with a reflected feature sequence swaps the two active spin directions under reflection.

Each step produces three probabilities and three signed peaks in mN·m·s. The label is the vertical component of the target’s angular momentum at the frame of maximum angular speed during the action. A negative peak is below −0.02, an unresolved peak lies within ±0.02 and a positive peak exceeds 0.02. Each hypothesis converts its peak to a turn using the estimated inertia and a learned effective duration of 25–120 ms. A bounded residual of up to 18° can represent opposing impulses. A signed peak alone does not determine the final turn.

The predictor averages the three turns, subtracts the V148 increment and integrates the difference. It keeps the first increment and multiplies each subsequent difference by `max(0, 1 − σ / 10°)^(k − 1)`, where σ is the standard deviation of the three turns at push k. This discounts later corrections when the hypotheses disagree while preserving earlier increments. A single gain of 0.25 scales the integrated correction, capped at ±90°. It corrects yaw only. The reported error measures the full SO(3) orientation, including any tilt.

The first implementation blended entire endpoint predictions. V144 tuning favored zero gain beyond the first step. A comparison of per-step updates and several disagreement thresholds on V144 selected the 10° rule above. Sign probabilities use a fitted temperature of 1.25. A second output estimates the risk of a V148 orientation error over 30°. It receives 62.5% of the weight in a log-odds blend, followed by a fitted offset per horizon. The angular radius combines V148 uncertainty with half the new turn spread. The `nospin` control restores the entire V148 prediction.

## What went into replay

Each example starts from a recorded post-probe observation and includes one to four issued commands. All suffixes and both controllers from a layout stay together. Future poses and measured momentum serve as labels only. The model sees no future visual updates or realized servo corrections. Replay revisits recorded examples during training and requires no simulator resets.

* **Fit through V140** used 7,582 suffixes from 2,350 layouts. A measured yaw increment above 30° in magnitude or a V148 SO(3) error above 30° triggered replay. Across 1,527 such endpoints, 1,280 suffixes qualified. Each epoch includes those suffixes twice at 0.75 weight per occurrence. The four horizon weights are 1, 1.25, 1.5 and 2. The loss combines circular endpoint and increment errors, the turn and peak of the measured sign, sign classification and severe-error probability.
* **Tune on V144** used 564 suffixes from 108 layouts, including 57 four-step forecasts. Their mean error fell from 14.17° to 14.08°.
* **Historical check on V148** pooled both controller arms on 107 layouts with at least one post-probe command. One of 108 layouts had no eligible suffix. These historical trajectories were excluded from fitting and calibration. A fresh closed-loop panel is required to assess the new policy.

## Historical results

| Horizon | Eligible windows | V148 mean | V150 mean | V150 under 10° | V150 over 30° |
|---|---:|---:|---:|---:|---:|
| 1 | 582 | 6.83° | 6.66° | 459 | 21 |
| 2 | 368 | 10.68° | 10.55° | 250 | 31 |
| 3 | 188 | 13.68° | 13.48° | 107 | 21 |
| 4 | 71 | 18.47° | 17.83° | 42 | 12 |

The four-step mean fell by 0.63°, while the counts below 10° and above 30° stayed unchanged. The High scene remained difficult at 31.80° across 17 windows. On seven windows where the last push turned the object by over 30°, the mean error rose from 10.09° to 10.67°. Overlapping windows share layouts and must be resampled together for paired uncertainty estimates.

The one-step peak error fell from 0.242 to 0.228 mN·m·s and the severe-error Brier score improved from 0.0384 to 0.0330. At four steps, peak error rose from 0.265 to 0.284 mN·m·s, sign accuracy fell from 77.5% to 71.8%, and the Brier score rose from 0.1547 to 0.1562. V150 predicted 9.18 severe outcomes against 12 observed. These results leave long-range uncertainty and extreme rotations unresolved.

## Reproduce the checks

From the repository root, use the existing CPU training environment and the native contact verifier. These commands compare against the published files without overwriting them.

```sh
python -m belief_lab.spin_windows
python -m belief_lab.spin_fit
python -m unittest discover -s tests -p test_belief_spin.py
```

The first command reconstructs the V148 suffix archive from the paired recordings and verifies each original source hash. The second runs 36 deterministic single-threaded epochs with seed 150069, recalibrates on V144 and checks the checkpoint and report. The unit tests cover reflection of momentum hypotheses, command-prefix causality, replay masking and the V148 control.
