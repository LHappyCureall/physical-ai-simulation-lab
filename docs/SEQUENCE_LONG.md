# V37–V38 · Learning from 72-second physical forecasts

[New eight-world test](../reference/sequence/long/blind.json) · [Earlier held-out tests](../reference/sequence/long/scores.json) · [Training log](../reference/sequence/long/training.json) · [V33 physics model](FIDELITY.md)

**Does memory help a model choose between two possible futures?** On eight newly simulated worlds the recurrent model averaged **89.95 mm and 96.57°** over 84 seconds. A fixed equal blend of the two forecasts did better on both measures. The learned model had the smallest mean position error during the first second after the second impact, then lost that advantage. Long-horizon rotation drift remains substantial.

This offline experiment runs alongside the Franka study. It tests free rigid bodies under prescribed force sequences, with no image updates during the rollout. The online controller uses its own frozen models. Its search times and success counts exclude this experiment.

## Frozen test protocol

We reused three independent [V33 captures](../reference/fidelity/) to compare on established splits. After training, we recorded [eight more worlds](../reference/sequence/long/data/manifest.json) with Isaac Sim 6.2.0-rc.14, CPU PhysX at 120 Hz, seed 38408. The new split uses the same held-out shape family and new initial conditions, probes, masses, friction and applied forces. All eight worlds had repeated impacts.

The V31 and V33 physics networks independently evolve each world at 60 Hz. Each receives geometry, the initial state, prescribed forces and a material estimate from a separate one-second probe. They retain their own states throughout. At 10 Hz the readout combines the two pose forecasts per object. Each cell below gives mean center error in **mm** and SO(3) geodesic error in **degrees** across worlds, frames and bodies.

| Split | Worlds × bodies × duration | V33 alone | Equal blend | Reset memory | Recurrent |
|---|---|---:|---:|---:|---:|
| F33FIVE | 48 × 5 × 24 s | 69.52 / 83.13 | 66.72 / 82.73 | 67.02 / 82.88 | 67.27 / 83.13 |
| F33EIGHT | 16 × 8 × 84 s | 104.42 / 103.51 | 99.66 / 101.63 | 98.84 / 102.24 | 98.01 / 102.64 |
| F33CONFIRM | 16 × 8 × 84 s | 100.57 / 101.24 | 99.19 / 97.00 | 99.31 / 96.47 | 99.49 / 96.52 |
| **S38BLIND, fresh** | **8 × 8 × 84 s** | **94.75 / 101.00** | **88.63 / 95.38** | **88.84 / 96.71** | **89.95 / 96.57** |

On S38BLIND the recurrent readout reduced mean error against V33 by 4.80 mm [−1.89, 10.99] and 4.43° [0.52, 8.55]. This comparison includes a second physical rollout and geometric postprocessing. Against the same two experts with equal weighting, the changes in error reduction were −1.32 mm [−2.66, 0.40] and −1.19° [−2.99, 0.51]. Against the separately trained reset control they were −1.11 mm [−2.24, 0.02] and 0.14° [−0.50, 0.85]. Intervals are descriptive paired 95% bootstrap percentiles over whole worlds, with 10,000 resamples and seed 18117. Eight worlds give limited precision.

### When the errors occur

| S38BLIND window | V33 alone | Equal blend | Reset memory | Recurrent |
|---|---:|---:|---:|---:|
| First second after impact 2 | 69.59 / 75.42 | 66.21 / 74.06 | 65.67 / 73.87 | 65.13 / 74.14 |
| Last six seconds | 101.68 / 111.62 | 103.18 / 101.66 | 103.98 / 103.12 | 106.79 / 103.23 |

A [new impact](../pose_lab/score.py) requires a pair impulse over 0.001 N s after 12 quiet physics ticks. The window contains the next ten sampled poses of all bodies, starting at the end of the 100 ms bin containing that impulse.

Equal blending uses the [V33 mean](../fidelity_lab/score.py) of positions and the sign-invariant chordal mean of rotations. All three blends use the same arena support projection and [overlap repair](../constrained_lab/separate.py) before scoring. V33 alone retains the original physical forecast. In the fresh test, a [separate geometric audit](../constrained_lab/overlap.py) found tile penetration above 5 mm in 69, 0, 30 and 10 of 188,160 body-pair samples, respectively, in table order. Repair can leave residual overlaps. Neither repair nor fusion changes the subsequent physics steps.

## What was trained

The [training inputs](../reference/coupled/training/manifest.json) are 192 four-body Isaac Sim worlds of 72 s each plus 24 disjoint validation worlds. Two [frozen rollouts](../sequence_lab/long_cache.py) traverse each world without teacher resets. The [readout](../sequence_lab/long_model.py) shares 3,387 parameters across bodies. Its 20 features include time, estimated mass and friction, applied impulse, recent predicted displacement and spin, nearest predicted center distance and expert disagreement. A 24-unit GRU and a three-output linear head choose separate interpolation weights for position and rotation and a horizontal correction around the arena center. The correction is bounded at 25% of the blended XY radius and tapers to zero as the predicted centers agree. Rotations use normalized, sign-aligned quaternion interpolation.

[Both fits](../sequence_lab/long_train.py) used the same initialization, sample order, features and AdamW schedule. The recurrent fit carries hidden state over the 720 frames and detaches gradients every 24 frames (2.4 s). The control initializes the same GRU from zero at every frame, retaining access to the most recent physical displacement. Each fit took 2,880 updates over eight passes in batches of 64 body tracks. Every 120 updates, including initialization, we evaluated all 72 seconds of the validation worlds. The objective adds ten times position error in metres to smoothed angular error in radians before geometric repair. Both fits selected update 2,760. Test scores did not enter checkpoint selection.

The inherited adaptive solver records a residual flag when the final norm exceeds 1% of the initial norm with a denominator floor of 10⁻⁶. The V31 and V33 training and validation rollouts flagged 9,358 and 10,507 of 933,120 world steps each. On S38BLIND they flagged [1,121](../reference/sequence/long/predictions/s38blind_v31.json) and [1,179](../reference/sequence/long/predictions/s38blind_full.json) of 40,320 steps each. We retained every step.

## Reproduction

The archived CPU checks verify model hashes, selection, source data, predictions and derived scores. The first command uses the earlier V33 archives. The second checks the new replication. The capture and training environments used Python 3.12 and PyTorch 2.11.0+cu128 for the learning jobs.

```powershell
python -m sequence_lab.long_score reference/sequence/long
python -m sequence_lab.long_blind reference/sequence/long
python -m unittest discover -s tests -p test_sequence_long.py
```

To regenerate the full training trajectories and check the fits and fresh test trajectories on the original hardware, use the following commands. The local cache is excluded from Git. Small solver differences can change contact branches on another device. The fresh test used CUDA for both expert rollouts. The older test experts used CPU.

```powershell
python -m sequence_lab.long_cache runs/long-cache
python -m sequence_lab.long_score reference/sequence/long --retrain runs/long-cache
python -m sequence_lab.long_blind reference/sequence/long --replay
```

To train and capture from scratch in a new directory, keep the previous reference archives and the cache above. The simulator command uses headless CPU PhysX with rendering disabled.

```powershell
$dest = 'runs/long-new'
python -m sequence_lab.long_train runs/long-cache $dest
python -m sequence_lab.long_score $dest --publish
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --splits s38blind --batch-size 8
python -m sequence_lab.long_blind $dest --publish
```
