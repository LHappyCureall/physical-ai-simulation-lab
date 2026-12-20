# V50 · Contact classification and long-horizon rotation

[New Isaac Sim worlds](../reference/continual/long/data/manifest.json) · [Physical forecasts](../reference/continual/long/physics.json) · [Training](../reference/continual/long/training.json) · [Paired results](../reference/continual/long/scores.json) · [Onset and velocity checks](../reference/continual/long/diagnostic.json) · [RGB-D replay](../reference/continual/long/camera.json)

**V50 ranks bodies in contact substantially better than a command-based predictor. It still struggles to identify when contact begins.** On eight new worlds the average precision of the joint model was 0.373 for any contact and 0.041 for contact onset. The corresponding command baselines were 0.198 and 0.138. Distinguishing these two targets matters for predicting rapid changes in rotation.

![Contact ranking by target, paired rotation intervals and the one-second freeze control](../reference/continual/long/rotation.png)

This study concerns free rigid bodies moving under prescribed forces. The Franka manipulation study uses a separate action-level model. These measurements describe open-loop body forecasts and archived camera updates. They offer no evidence of a change in robot success rate or planning latency.

## What the contact model learns

A forecast covers a body and a 100 ms time bin. A positive bin contains at least one net normal impulse above 0.001 N·s between that body and another object. [Scoring](../continual_lab/long_events.py) uses every pair at 120 Hz. Sustained contact can produce many positive bins. A separate [onset check](../continual_lab/long_diagnostic.py) counts a body's first contact and any new contact after at least twelve quiet ticks. A contact with a second neighbor while the first is still active can therefore leave the onset count unchanged.

Eight new 84-second worlds, each with eight irregular bodies, provide 53,760 body bins. Of these, 4,884 contain a contact and 1,018 contain an onset. The mean predicted contact probability is 7.88% against an observed 9.08%. The table reports average precision (AP, higher is better) and Brier score (lower is better).

| Predictor | Contact AP | Contact Brier | Contact AP after 1 s | Onset AP | Onset AP after 1 s |
|---|---:|---:|---:|---:|---:|
| Training frequency | 0.091 | 0.08442 | 0.084 | — | — |
| Command clock | 0.183 | 0.08087 | 0.103 | — | — |
| Clock and recent body command | 0.198 | 0.08083 | 0.112 | 0.138 | 0.078 |
| Joint V50 | **0.373** | **0.07160** | **0.324** | 0.041 | 0.034 |

* The clock estimates separate training frequencies for the first ten bins, then for each phase in the nine-bin pulse cycle. The exploratory command control also checks whether that body received a pulse in the current or previous eight bins. Both controls use training data only.
* Relative to the clock, AP rose by 0.190 [0.149, 0.230] and the Brier score fell by 0.00927 [0.00679, 0.01233]. Both improved in all eight worlds. The onset columns reuse the two contact scores without fitting them to onset labels. The recent-command and onset comparisons are exploratory.
* We average the three model probabilities before computing each world's AP, grouping all tied scores. Every world has equal weight. Intervals throughout this report are 95% percentile intervals from 10,000 paired bootstrap draws of whole worlds with seed 18117. They describe variation among worlds and do not adjust for multiple comparisons.

## How the world model changes

The [new readout](../continual_lab/long_train.py) takes the two frozen 60 Hz physical forecasts, initial pose and twist, geometry, an independently measured probe response and known force commands. The trajectories advance independently of the correction. No later measured poses, impulses or true masses are inputs to the open-loop predictor.

1. The [V46 router](PASSAGE_LONG.md) and [V48 spin features](RETURN_LONG.md) supply 56 channels per body, including the two experts' angular momentum estimates and one-second running means. The anchor follows V46 for ten frames, then keeps its one-second forecast. Seven extra channels encode the up direction in the anchor frame, the relative rotation to the live V46 estimate and elapsed time capped at one second.
2. A 24-unit GRU with 6,583 trainable parameters including both output heads maps these 63 channels to a contact probability $p$ and two three-vectors $u,v$. The network interpolates $d=(1-p)u+pv$ and predicts the rotation $R=R_{anchor} \exp([a d/\sqrt{1+\|d\|^2}]_\times)$. The age factor $a$ increases from 0.1 to 1 over the first ten frames. The correction stays below one radian relative to the anchor. This bound limits drift but can miss a large net rotation.
3. The loss adds the failure-weighted absolute rotation error in radians, 0.25 times the weighted increment error and binary cross entropy for the contact label. Increment losses use adjacent predictions within each 24-frame training block. The [V45 weights](../passage_lab/long_train.py) emphasize large errors around repeated impacts. The angular momentum features remain available throughout training. V50 uses no separate momentum penalty.
4. The packed 60 Hz training records contain scene-wide contact flags. For each flagged tick we assign the nearest pair of body centers at the end of the tick. Six ticks form one bin. This weak label can misidentify a pair or miss simultaneous contacts. The scoring targets come from the complete 120 Hz impulse arrays.

### Training and isolation

The training pool contains 192 four-body worlds of 72 seconds each from I27TRAIN (seed 27104), with 26,620 positive proxy labels among 552,960 bins. I27VAL (seed 27204) has 24 worlds and 2,878 positives in 69,120 bins. Training, validation and test geometries are disjoint. The [split check](../continual_lab/long_score.py) also checks the seed against the previous test cohorts. Historical test trajectories stay outside fitting and checkpoint selection.

The six single-threaded CPU fits reuse the verified V38 physics cache. Each fit runs six epochs of 180 AdamW updates at learning rate 0.001, weight decay 0.01 and gradient norm cap 1. Batches contain 128 tracks. Recurrent state carries through all 720 frames of a track with gradients truncated every 24 frames. Three paired seeds and two objectives give **6,480 updates**. Validation minimizes half the mean angle plus half the repeated-impact angle plus one quarter of the increment error. For seeds 50031, 50032 and 50033, the selected steps were 180, 720 and 180 with contact supervision and 360, 180 and 180 without it.

## Does the correction improve motion?

[Isaac Sim 6.2.0-rc.14](../reference/continual/long/data/manifest.json) recorded C50BLIND with CPU PhysX, TGS and continuous collision detection. Seed 50408 draws fresh initial conditions, forces and materials from the established held-out shape family. Every world had collisions. The [physical rollout](../continual_lab/long_blind.py) kept all 40,320 solves per expert including 1,409 and 1,185 that missed their convergence criteria.

The 10 Hz orientation errors are shortest rotation angles. We average errors across training seeds within each world before averaging worlds. The repeated-impact mask starts a full one-second window at each return to contact following at least 12 quiet ticks for the same body. Overlaps count once. It covers 8,156 body frames, including 936 turns of at least 10° in 100 ms. The first scored increment runs from 0.1 to 0.2 seconds.

| Predictor | All poses ° | Repeated impacts ° | Final 6 s ° | Repeated increment ° | Rapid repeated increment ° |
|---|---:|---:|---:|---:|---:|
| Hold initial pose | 110.93 | 109.57 | 117.17 | 3.955 | 28.892 |
| Freeze V46 at 1 s | **95.63** | **91.10** | 109.62 | 3.989 | 28.894 |
| V46 | 97.63 | 96.35 | **99.23** | 4.802 | 29.450 |
| V48 | 98.16 | 95.49 | 104.30 | 4.269 | 28.990 |
| Train without contact loss | 96.98 | 92.41 | 110.78 | 4.138 | 28.909 |
| Use training frequency as gate at inference | 96.93 | 92.33 | 110.31 | 4.275 | 28.945 |
| Joint V50 | 96.84 | 92.17 | 110.29 | 4.279 | 28.959 |

* V48 minus V50 repeated-impact error averaged 3.32° [−2.97°, 9.66°], with five of eight worlds improving. Overall the change was 1.32° [−4.62°, 7.80°]. In the final six seconds V50 regressed by 5.98° [−2.50°, 13.76°].
* Removing contact supervision increased repeated-impact error by 0.238° [0.037°, 0.433°]. Replacing the learned gate with the training prevalence increased it by 0.165° [0.023°, 0.314°]. The stronger comparison is the frozen anchor. V50 beat it on only two of eight worlds.
* The [velocity check](../continual_lab/long_diagnostic.py) integrates $R I R^T \omega$ from logged 120 Hz poses and velocities using the recorded mass only in the reference. Predicted momentum uses probe mass and the [V48 secant approximation](RETURN_LONG.md#cross-check-against-120-hz-velocities). Repeated-impact error in mN·m·s was 0.09678 for the frozen anchor, 0.10500 for V48 and 0.10459 for V50. The contact loss ablation scored 0.10096. We see little evidence of improved rapid angular dynamics.

### Separate historical replay

The [audit](../continual_lab/long_score.py) rechecks the archived hashes and per-world V48, V46 and static controls on R48BLIND, P46BLIND, R42BLIND, F33EIGHT, F33CONFIRM, S38BLIND and H40BLIND. These 72 previously studied worlds provide a replication check. They are excluded from the eight-world primary estimate.

| Historical predictor | All poses ° | Repeated impacts ° | Final 6 s ° |
|---|---:|---:|---:|
| Freeze V46 at 1 s | 93.34 | 90.80 | 105.69 |
| V48 | 97.42 | 95.23 | 108.89 |
| Joint V50 | 93.88 | 91.45 | 105.70 |

V50 reduced repeated-impact error against V48 by 3.78° [1.40°, 6.12°] in aggregate and improved in 51 of 72 worlds. The frozen anchor remained ahead by 0.66° [0.16°, 1.17°]. Contact AP was 0.367 against 0.195 for the command clock and 0.108 for a constant score.

### Camera feedback

The [fixed-clock RGB-D audit](../continual_lab/long_camera.py) replays three archived groups of eight five-body worlds, each lasting 18 seconds. Every method receives the same accepted observations for a given rate. Predictions include each boundary before using the new observation. The frozen V46 adaptive schedule has 1,241 accepted bursts out of 1,272 scheduled and allows rate changes only at accepted common boundaries. Camera costs differ across rates.

| Refresh | V48 ° | V50 ° | V48 after repeats ° | V50 after repeats ° | V50 contact AP |
|---|---:|---:|---:|---:|---:|
| 1 Hz | 7.150 | 11.519 | 12.430 | 15.762 | 0.516 |
| Adaptive | 4.356 | 7.021 | 7.130 | 8.739 | 0.519 |
| 5 Hz | 2.381 | 3.346 | 4.721 | 5.522 | 0.555 |

**Keep the V48 orientation predictor for camera resets.** V50 regressed at every acquisition rate. Training on long uninterrupted tracks leaves very few examples near a fresh observation. A follow-up should train with variable observation gaps and evaluate recovery on unseen sequences.

## Reproduce

Use the [V48 environment](RETURN_LONG.md#reproduce) from the repository root. The following commands run the tests, recompute scores on all 80 worlds, and replay the onset, velocity and camera checks.

```powershell
python -m unittest discover -s tests -p 'test_continual_long*.py'
python -m continual_lab.long_score reference/continual/long
python -m continual_lab.long_diagnostic reference/continual/long
python -m continual_lab.long_camera reference/continual/long
python -m continual_lab.long_figure reference/continual/long
```

To verify the two CPU physics forecasts and reproduce the six training runs, retain the earlier reference archives and regenerate the V38 CUDA cache or reuse a matching cache. The training audit compares the histories, weights and test results.

```powershell
python -m continual_lab.long_blind reference/continual/long
python -m sequence_lab.long_cache runs/c50-cache
python -m continual_lab.long_score reference/continual/long --retrain runs/c50-cache
```

For a fresh capture use a new output folder and the Isaac Sim launcher, then the training environment for the remaining commands.

```powershell
& C:/omninverse/python.bat object_generate.py --out runs/c50/data --splits c50blind --batch-size 8
python -m continual_lab.long_blind runs/c50 --publish
python -m continual_lab.long_train runs/c50-cache runs/c50
python -m continual_lab.long_score runs/c50 --publish
python -m continual_lab.long_diagnostic runs/c50 --publish
python -m continual_lab.long_camera runs/c50 --publish
python -m continual_lab.long_figure runs/c50
```
