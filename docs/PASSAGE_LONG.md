# V45–V46 · Rotation drift after repeated impacts

[New Isaac Sim data](../reference/passage/long/data/manifest.json) · [Training](../reference/passage/long/training.json) · [Calibration](../reference/passage/long/filter.json) · [World scores](../reference/passage/long/scores.json) · [Motion audit](../reference/passage/long/motion.json) · [Camera study](../reference/passage/long/camera.json)

**V46 produces smoother rotations. Reliable long-range orientation prediction remains open.** In eight fresh simulations, the mean orientation error on repeatedly struck bodies fell from 93.27° with V42 to 91.57° with V46. The paired interval includes no change. A separate replay of 56 historical worlds gave 97.08° and 97.11° respectively.

This study uses free bodies, initial probe observations and prescribed forces. It measures angular prediction and recorded RGB-D observation schedules. The Franka experiments have their own data, camera loop and planning timer.

![V42 minus V46 angular errors. Both cohorts show lower rotation increment error. The intervals for absolute orientation include zero.](../reference/passage/long/paired.png)

## Eight fresh 84-second simulations

Isaac Sim 6.2.0-rc.14 ran CPU PhysX at 120 Hz with seed 46408. P46BLIND changes the initial states, materials and forces while retaining the earlier held-out family of eight irregular bodies. All eight worlds experienced collisions. At 60 Hz the two [frozen physical experts](../reference/passage/long/physics.json) reported 1,235 and 1,072 unconverged steps out of 40,320 each. We kept every step.

Each cell gives mean error in degrees. The readout predicts every 100 ms without camera resets. We average the three training seeds within each world and give each world equal weight. The increment compares the predicted and observed world-frame rotations from the previous sample to the current one. The first predicted sample has no previous prediction.

| Method | All poses | Repeated impacts | Final 6 s | Increment | Increment after repeats |
|---|---:|---:|---:|---:|---:|
| Hold initial attitude | 107.65 | 104.06 | 106.98 | 1.09 | 3.23 |
| V38 memory | 94.69 | 92.73 | 108.26 | 2.44 | 5.52 |
| V40 clipped | 95.31 | 93.28 | 108.78 | 3.05 | 6.47 |
| V42 hard replay | 95.28 | 93.27 | 108.19 | 2.61 | 5.74 |
| V45 uniform weights | 94.18 | 92.50 | 108.48 | 2.12 | 4.92 |
| V45 failure weights | 94.53 | 92.11 | 108.18 | 2.07 | 4.80 |
| Uniform with V46 filter | 94.21 | 92.20 | 108.11 | 1.60 | 3.92 |
| V46 failure weights and filter | 94.52 | 91.57 | 107.64 | 1.60 | 3.93 |

The [evaluation mask](../refine_lab/long_score.py) uses per-body impulses above 0.001 N s. Each body needs another contact after 12 quiet ticks. We retain complete one-second windows from that onset, count overlaps once and evaluate only the impacted body. This gives 9,751 eligible body frames out of 53,760. The following intervals use 10,000 paired world bootstrap draws with seed 18117.

* V46 reduced repeated-impact pose error in six worlds. The V42 minus V46 difference was 1.70° with a 95% interval of [−0.70°, 4.35°]. Failure weighting alone, with both methods filtered, gave 0.63° [−1.19°, 2.44°].
* Repeated-impact increment error dropped by 1.81° [1.08°, 2.60°] against V42, improving in all eight worlds. The filter contributed 0.87° [0.53°, 1.22°] relative to the same weighted head without filtering.
* The static baseline gives only 3.23° increment error. In an **exploratory** split by observed motion, just 965 of 9,751 affected frames turned at least 10° over 100 ms. On those frames V42 scored 33.38°, V46 scored 27.37° and holding still scored 27.52°. The difference between holding still and V46 was 0.15° [−0.51°, 0.86°]. Reduced jitter alone gives weak evidence of learning the direction of a fast spin.
* The [historical check](../passage_lab/long_motion.py) pools F33EIGHT, F33CONFIRM, S38BLIND, H40BLIND and R42BLIND by world. V42 to V46 increment error after repeats fell from 6.55° to 4.34°. Overall pose error rose from 99.37° to 99.86° and final-six-second error rose from 110.71° to 111.73°. Keep this separate from the new primary cohort.

## What was trained

The [router](../passage_lab/long_train.py) learns a scalar location along the short arc between the physical experts. A 24-unit GRU consumes the 44 causal [V42 features](REFINE_LONG.md) and produces a bounded coordinate through a tanh. The frozen V38 estimate and the proposed point share an axis relative to the experts' midpoint. The output moves along this arc by an amount gated by elapsed time and angular disagreement. At zero disagreement the gate vanishes. Predicted orientations never modify the two physical trajectories.

* We reused the verified V38 physics cache for 192 training and 24 validation worlds. Each has four bodies and 72 seconds. Training reads every 10 Hz sample in order per track. Each 24-step block carries the last hidden state with a detached gradient. The loss adds weighted mean geodesic pose error and weighted mean world-frame increment error within that block.
* The packed 60 Hz training shards retain one contact flag per scene. We associate the nearest pair of centers at the end of each flagged tick, then mark each body's repeated contacts after six quiet ticks. This proxy can miss simultaneous contacts. The resulting 67,723 training frames and 7,794 validation frames are used only for supervision and selection. Evaluation uses the full 120 Hz pair records.
* The default loss weight is one. On repeated-impact frames add twice the sum of the V38 pose miss divided by π and the V38 increment miss divided by 0.35 radians, each capped at one. The mean training weight was 1.187. Uniform uses the same initialization and shuffled track order with unit weights.
* Three paired seeds, two loss variants, eight epochs and 360 updates per epoch give **17,280 AdamW updates**. Each step uses 64 tracks, learning rate 0.001 and gradient norm limit one. We select a checkpoint every epoch using half the mean angle plus half the repeated-contact angle plus the mean increment error on validation. Selected steps were 360, 720 and 2,160 for uniform and 360, 2,160 and 2,160 for weighted.

The [causal filter](../passage_lab/long_filter.py) blends the current prediction toward the previous estimate after aligning quaternion signs. It resets at each accepted observation. Retention scales with the same disagreement gate and falls with commanded impulse magnitude. On validation we searched six retention values from zero to 0.98 using the three weighted heads and the same selection criterion. The selected 0.98 applies to both filtered variants.

## Adaptive RGB-D replay

The [scheduler](../passage_lab/long_camera.py) transfers the [V44 training setup](STEER_LONG.md) to a collision-weighted objective. It learns from 751 eligible world-seconds in four recorded development cohorts. The target sums the benefit of a faster camera using V42 errors and gives extra weight to repeatedly struck bodies before averaging and applying the inverse hyperbolic sine. Leave-one-cohort-out selection tested extra weights of 0, 1, 3 and 7. Equal importance for overall and repeated-body error chose 1. Each decision uses only the latest shared observation and a one-second preview of known commands.

The 24 archived replay worlds from I25FIVE, R23FIVE and S21FIVE use the same V46 stabilized prediction heads across all rows. Each cohort contains eight five-body worlds lasting 18 seconds. The adaptive methods give four worlds 5 Hz and four 1 Hz, preserving assignments after a failed common observation. Predictions at each observation time are scored before the reset. V46 accepted 1,241 out of 1,272 scheduled bursts. The fixed rates have different budgets.

| Acquisition policy | All poses ° | Repeated impacts ° |
|---|---:|---:|
| Fixed 1 Hz | 7.15 | 12.44 |
| Random, 5,000 schedules | 4.76 | 8.57 |
| Command magnitude | 4.82 | 7.85 |
| V42 disagreement | 4.44 | 7.11 |
| V44 learned value | 4.27 | 7.15 |
| V46 weighted value | 4.36 | 7.13 |
| Fixed 5 Hz | 2.38 | 4.72 |

V44 still gives the lowest overall error under the shared budget. V42 gives the lowest error for repeated impacts. The three allocation groups offer limited evidence for replacing either policy.

## Reproduce

From the repository root, use the [V42 environment](REFINE_LONG.md#reproduce). These commands check archived weights and predictions, recompute all scores and replay the camera allocation study.

```powershell
python -m unittest discover -s tests -p 'test_passage_long*.py'
python -m passage_lab.long_score reference/passage/long
python -m passage_lab.long_motion reference/passage/long
python -m passage_lab.long_camera reference/passage/long
```

To replay the two CPU physical experts and all six training runs, regenerate the original V38 CUDA forecast cache or reuse one with the matching hashes. The CPU checks use one PyTorch thread.

```powershell
python -m passage_lab.long_blind reference/passage/long
python -m sequence_lab.long_cache runs/p46-cache
python -m passage_lab.long_filter runs/p46-cache reference/passage/long
python -m passage_lab.long_score reference/passage/long --retrain runs/p46-cache
```

For a new capture and fit, keep the earlier reference archives and use a fresh output directory. The first command uses the Isaac Sim Python launcher. The remaining commands use the training environment and the V38 cache above.

```powershell
& C:/omninverse/python.bat object_generate.py --out runs/p46/data --splits p46blind --batch-size 8
python -m passage_lab.long_blind runs/p46 --publish
python -m passage_lab.long_train runs/p46-cache runs/p46
python -m passage_lab.long_filter runs/p46-cache runs/p46 --publish
python -m passage_lab.long_score runs/p46 --publish
python -m passage_lab.long_motion runs/p46 --publish
python -m passage_lab.long_camera runs/p46 --publish
python -m passage_lab.long_figure runs/p46
```
