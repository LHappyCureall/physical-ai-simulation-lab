# V39–V40 · Contact context and long-horizon rotation

[All scores and per-world errors](../reference/horizon/long/scores.json) · [Fresh Isaac Sim capture](../reference/horizon/long/data/manifest.json) · [V38 study](SEQUENCE_LONG.md)

**The new graph model did not beat V38 consistently.** On eight newly simulated 84-second worlds, it reduced mean orientation error against the matched local model from 101.97° to 101.38°. The earlier V38 recurrent fusion reached 100.95°. The graph model predicted smaller errors over the final six seconds than V38, yet its frame-to-frame rotation errors were higher in all five test sets.

This experiment studies free rigid bodies under prescribed impulses. It has separate inputs, training and scoring from the online Franka experiments. We kept the online controller unchanged for this study.

## Where the correction helps and hurts

[H40BLIND](../reference/horizon/long/data/) uses eight new worlds, each with eight objects. We fixed the test seed at 40408 and generated independent initial states, materials and force schedules in Isaac Sim 6.2.0-rc.14 with CPU PhysX at 120 Hz. The same held-out shape family appears in previous tests. The test data never enter training or checkpoint selection.

| H40BLIND, lower is better | Equal blend | V38 recurrent | Local residual | Graph residual |
|---|---:|---:|---:|---:|
| Mean center error, mm | 101.90 | 100.98 | 102.97 | 102.66 |
| Mean orientation error, ° | 101.59 | 100.95 | 101.97 | 101.38 |
| First second after second impact, ° | 77.66 | 77.05 | 81.08 | 79.04 |
| First second after eighth impact, ° | 93.41 | 93.44 | 95.36 | 94.21 |
| Last six seconds, ° | 118.19 | 117.89 | 116.23 | 116.64 |
| Rotation increment error per 100 ms, ° | 3.50 | 3.04 | 3.73 | 3.81 |

The [impact detector](../spatial_lab/score.py) starts a new event when a pair impulse exceeds 0.001 N s after 12 quiet ticks. We average ten 10 Hz samples of all bodies starting at the end of the event bin. All eight worlds supplied complete windows for both events. Increment error compares the predicted and observed relative rotations between consecutive frames using the smoothed geodesic loss. A lower absolute orientation error can coincide with a less faithful sequence of turns.

We averaged the three training runs' errors **within each world**, then computed 95% percentile intervals using 10,000 paired world resamples with seed 18117. A positive difference means lower error for the graph model. The absolute orientation gain against Local was 0.59° [−0.69°, 1.75°] and against V38 it was −0.44° [−3.16°, 2.17°]. The graph model's increment error exceeded V38 by 0.78° [0.44°, 1.14°]. These small-sample intervals describe this set of runs. Repeated fits of the same worlds do not enlarge the independent test set.

### Cross-checks

Each cell gives mean center error in millimetres and SO(3) geodesic error in degrees across bodies, frames and worlds. The local and graph columns average the errors of three separately trained networks. Each network produces its own full trajectory. All test sets use open-loop physics after an initial material probe.

| Split | Worlds × bodies × seconds | Equal blend | V38 recurrent | Local residual | Graph residual |
|---|---|---:|---:|---:|---:|
| F33FIVE | 48 × 5 × 24 | 66.72 / 82.73 | 67.27 / 83.13 | 67.53 / 85.13 | 67.35 / 84.03 |
| F33EIGHT | 16 × 8 × 84 | 99.66 / 101.63 | 98.01 / 102.64 | 100.81 / 102.51 | 100.51 / 102.23 |
| F33CONFIRM | 16 × 8 × 84 | 99.19 / 97.00 | 99.49 / 96.52 | 100.33 / 97.47 | 100.06 / 96.96 |
| S38BLIND | 8 × 8 × 84 | 88.63 / 95.38 | 89.95 / 96.57 | 89.58 / 94.29 | 89.39 / 94.61 |
| H40BLIND | 8 × 8 × 84 | 101.90 / 101.59 | 100.98 / 100.95 | 102.97 / 101.97 | 102.66 / 101.38 |

## Method and controls

The [frozen V31 and V33 networks](FIDELITY.md) evolve their own 6-DOF states under the 60 Hz implicit solver. The midpoint uses the two predicted centers and sign-aligned unit quaternions. Every 100 ms a [shared GRU](../horizon_lab/long_model.py) predicts a tangent vector in the midpoint body's frame. We bound its norm below π/3 and right-multiply the midpoint by its exponential map. Both physics branches continue independently. The GRU carries memory across frames and receives no later reference poses or measured pair impulses.

The graph uses relative motion over the most recent 100 ms interval in each physical prediction. For every pair we compute the closest approach of their linearly interpolated centers. A weight of one within 80 mm falls linearly to zero at 160 mm. The pooled features describe proximity, direction and the cross product of relative direction and displacement. These approximate potential contacts and can miss the actual contact point or torque. The **Local** ablation zeros precisely these 14 features and retains the 27 per-body features, model size, optimizer, initial weights, training order and validation rule. Both models still receive trajectories from the interacting physical experts.

All methods use the same [support projection](../pose_lab/score.py) and [pair repair](../constrained_lab/separate.py). A changed angle alters shape extents and can therefore change the corrected center. On H40BLIND, the independent penetration check found 17, 16 and 27 body-pair samples above 5 mm out of 188,160 in the three graph runs. V38 recurrent fusion had four. H40BLIND's [V31](../reference/horizon/long/predictions/h40blind_v31.json) and [V33](../reference/horizon/long/predictions/h40blind_full.json) solvers flagged 1,303 and 1,508 steps out of 40,320 each under their inherited residual rule. We retained all frames.

### Training and selection

[Training](../horizon_lab/long_train.py) used the V38 physics cache derived from [192 training worlds and 24 validation worlds](../reference/coupled/training/manifest.json), each with four bodies over 72 seconds. A 32-unit GRU and a three-component output have 7,299 parameters. The loss adds the smoothed absolute angle to 0.1 times the smoothed relative rotation error over adjacent samples within each unrolled block. AdamW used a learning rate of 0.001 and batches of 64 body tracks. Hidden state continued across 24-frame gradient truncations. Each fit made eight passes and 2,880 optimizer updates.

We selected the trained checkpoint with lowest mean validation angle over all 720 frames, evaluating every 120 updates. The untrained midpoint scored 96.47°. The training logs contain every checkpoint and both controls.

| Seed | Local step | Local validation ° | Graph step | Graph validation ° |
|---|---:|---:|---:|---:|
| [40038](../reference/horizon/long/model/training.json) | 2640 | 95.93 | 2160 | 96.19 |
| [40039](../reference/horizon/long/replica1/training.json) | 2640 | 96.22 | 480 | 96.21 |
| [40040](../reference/horizon/long/replica2/training.json) | 2160 | 96.16 | 2640 | 95.89 |

## Separate 24-second RGB-D study

**The largest gain came from measured state refreshes.** At 5 Hz, the earlier V38 recurrent model had the lowest orientation error. It outperformed the graph correction in each of the eight camera worlds. These are the first eight five-body F33FIVE worlds with [archived calibrated RGB-D images](../reference/fidelity/data/atlas.json), separate from the 84-second eight-body tests. The camera study uses geometry inferred from a scan.

The [camera replay](../horizon_lab/long_visual_inputs.py) recovered 14,241 of 14,280 body poses from image triplets. We started every method with the same initial state, materials estimated from an independent probe, and prescribed forces. Within a rate, every method used the same image schedule. We accepted a complete pose and twist for all five objects in 182 of 184 scheduled 1 Hz updates and 936 of 952 at 5 Hz. The 1 Hz schedule samples every fifth triplet. A failed update extended the previous prediction. Every case stayed in the denominator.

Each [readout](../horizon_lab/long_visual.py) predicted through the update time **before** receiving its measurement. An accepted triplet initialized both physics branches for the next segment and reset the recurrent state. We left the probe estimate fixed. Hold keeps the last accepted pose. V33 uses a single physical model with the same raw refreshes. All methods scored 240 poses per body at 10 Hz, including missed updates and both quiet and moving intervals. The [scores](../reference/horizon/long/visual_scores.json) include paired comparisons, both pre-burst schedules and the impact windows. Each cell below gives mean mm / degrees.

| Method | Open | 1 Hz | 5 Hz |
|---|---:|---:|---:|
| Hold | 262.65 / 101.99 | 33.70 / 9.60 | 10.82 / 3.09 |
| V33 | 62.51 / 81.54 | 5.13 / 5.84 | 1.39 / 1.50 |
| Equal blend | 57.55 / 75.31 | 5.36 / 5.75 | 1.66 / 1.48 |
| V38 recurrent | 56.92 / 74.73 | 5.35 / 5.74 | 1.66 / 1.48 |
| Local residual | 58.30 / 78.45 | 9.58 / 17.35 | 5.83 / 11.72 |
| Graph residual | 58.09 / 76.40 | 9.41 / 14.05 | 4.73 / 7.99 |

On the 5 Hz schedule, graph context reduced angular error against Local by 3.73° [3.20°, 4.31°]. Graph still exceeded V38 by 6.51° [5.95°, 7.19°]. At the scheduled 5 Hz endpoints alone the errors were 9.24° and 2.06°, respectively. In the second-impact windows these errors were 7.10° and 1.38°. The rates compare different observation budgets. Only comparisons **within** a rate isolate the readout change.

### Why did the angular correction hurt?

We [checked expert agreement after scoring](../reference/horizon/long/visual_agreement.json). At 5 Hz the V31 and V33 orientations differed by at most 1° on 9,483 of 9,600 body-frames. Even there, Graph moved their midpoint by 7.27° on average, compared with 0.002° for V38. Mean angular error on those frames reached 7.83° for Graph and 1.27° for V38. This post hoc diagnostic suggests a follow-up experiment with a correction that vanishes as the physical experts agree and training that includes measured resets. No threshold was fitted on these test worlds.

### Exploratory follow-up on the same data

After inspecting the errors above, we fixed one [angular limit](../horizon_lab/long_gate.py) and reapplied all three trained graph models. A rotation halfway between the physics predictions is half their mutual geodesic distance from each endpoint. We used that distance as a radius around the midpoint. If the learned correction exceeded this radius, we preserved its direction and clipped its magnitude. Coincident experts therefore admit zero correction. This rule uses only the current pair of predictions. We kept the physical trajectories, GRU states and original scores, and repeated the same support and overlap repair after clipping.

The [exploratory results](../reference/horizon/long/exploratory.json) reuse test cases that informed the diagnosis. They require independent confirmation. The final column counts body-frames where the proposed rotation was clipped, averaged over the three training seeds.

| Evaluation | Original graph ° | Limited graph ° | V38 recurrent ° | Clipped |
|---|---:|---:|---:|---:|
| Camera worlds, open | 76.399 | 74.979 | 74.726 | 52.59% |
| Camera worlds, 1 Hz | 14.054 | 5.750 | 5.735 | 99.21% |
| Camera worlds, 5 Hz | 7.993 | 1.486 | 1.481 | 99.91% |
| F33FIVE, open | 84.030 | 83.071 | 83.127 | 53.28% |
| F33EIGHT, open | 102.229 | 101.922 | 102.635 | 27.50% |
| F33CONFIRM, open | 96.964 | 96.631 | 96.521 | 28.87% |
| S38BLIND, open | 94.609 | 94.239 | 96.570 | 32.53% |
| H40BLIND, open | 101.384 | 101.083 | 100.947 | 26.38% |

At 5 Hz, clipping reduced the position error from 4.73 to 1.66 mm and returned the angular error to within 0.005° of the earlier V38 readout. Almost every update was clipped. On the fresh 84-second cohort, clipping reduced position error from 102.66 to 102.38 mm and angular error by 0.30° [−0.09°, 0.65°]. The difference from V38 remained inconclusive. The results support limiting corrections when the experts already agree. Large open-loop errors persist when the experts diverge.

## Reproduce

The CPU scorer checks the source trajectories, six fitted checkpoints, validation selections and held-out comparisons. The second command additionally reruns the two fresh 84-second physical forecasts on CPU. The experiment used Python 3.12 and PyTorch 2.11.0+cu128.

```powershell
python -m unittest discover -s tests -p 'test_horizon_long*.py'
python -m horizon_lab.long_score reference/horizon/long
python -m horizon_lab.long_blind reference/horizon/long
python -m horizon_lab.long_visual_inputs reference/horizon/long
python -m horizon_lab.long_visual reference/horizon/long
python -m horizon_lab.long_visual_agreement reference/horizon/long
python -m horizon_lab.long_gate reference/horizon/long
```

To repeat training, reuse the V38 cache or regenerate it with CUDA. A different solver or device can change late collision branches and archive hashes.

```powershell
python -m sequence_lab.long_cache runs/h40-cache
python -m horizon_lab.long_score reference/horizon/long --retrain runs/h40-cache
```

For a new run, retain the earlier reference archives. The capture runs without rendering.

```powershell
$dest = 'runs/h40-new'
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --splits h40blind --batch-size 8
python -m horizon_lab.long_blind $dest --publish
python -m horizon_lab.long_train runs/h40-cache $dest
python -m horizon_lab.long_score $dest --publish
python -m horizon_lab.long_visual_inputs $dest --publish
python -m horizon_lab.long_visual $dest --publish
python -m horizon_lab.long_visual_agreement $dest --publish
python -m horizon_lab.long_gate $dest --publish
```
