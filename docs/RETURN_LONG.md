# V47–V48 · Angular momentum and rotation memory

[New Isaac Sim worlds](../reference/return/long/data/manifest.json) · [Training](../reference/return/long/training.json) · [Memory calibration](../reference/return/long/memory.json) · [Paired scores](../reference/return/long/scores.json) · [120 Hz audit](../reference/return/long/velocity.json) · [Camera replay](../reference/return/long/camera.json)

**V48 improved the angular momentum estimate after repeated impacts. It still lost to freezing the predicted pose after one second.** On eight new worlds the average orientation error rose from 93.52° with V46 to 94.41° with V48. The final six seconds were particularly difficult. The most useful result for control is the comparison under identical RGB-D resets, where both models clearly outperform simply retaining the last observation.

![Open-loop differences versus V46, fixed RGB-D schedules, and the velocity-based momentum check](../reference/return/long/rotation.png)

These experiments concern free rigid bodies and prescribed forces. The Franka placement trials use a separate controller. The figures below measure rotation prediction and exclude robot planning latency.

## The new experiment

[Isaac Sim 6.2.0-rc.14](../reference/return/long/data/manifest.json) recorded R48BLIND at 120 Hz with CPU PhysX, TGS and continuous collision detection. Seed 48408 gives eight new 84-second worlds with eight objects each. The test retains the previous held-out shape family and draws fresh initial conditions, materials and forces. Every world had inter-object collisions.

Two [physical forecasts](../reference/return/long/physics.json) use only the probe, initial poses and twists, geometry, and known control inputs. Both evolve independently at 60 Hz and return a pose every 100 ms. Of 40,320 solves per expert, 1,301 and 1,312 failed their respective convergence checks. We kept all predictions. The angular readout leaves the physical trajectories unchanged.

The score for each world averages the errors from three training seeds. World means receive equal weight. A repeated impact concerns the same body returning to contact after 12 quiet physics ticks. The impulse threshold is 0.001 N·s. Each qualifying onset starts a complete one-second window. Overlaps count once. Of 53,760 body frames, 8,806 occurred in these windows and 974 turned by at least 10° over the preceding 100 ms. The first increment runs from 0.1 to 0.2 seconds.

| Open-loop predictor | All poses ° | Repeated impacts ° | Final 6 s ° | Repeated increment ° | Repeated spin error mN·m·s |
|---|---:|---:|---:|---:|---:|
| Hold initial pose | 109.33 | 112.19 | 114.16 | 3.870 | 0.09398 |
| Freeze V46 at 1 s | 92.40 | 94.32 | 102.44 | 3.868 | 0.09400 |
| V46 | 93.52 | 97.37 | 103.00 | 4.703 | 0.11407 |
| V46 head with V48 filter | 94.69 | 96.62 | 107.92 | 4.131 | 0.10101 |
| No momentum loss | 94.39 | 96.25 | 108.38 | 4.133 | 0.10111 |
| Reset new recurrent state and remove running means | 94.14 | 96.33 | 108.19 | 4.126 | 0.10089 |
| V47 head with V46 filter | 94.09 | 97.66 | 105.04 | 4.625 | 0.11210 |
| **Full V48** | **94.41** | **96.23** | **108.16** | **4.134** | **0.10112** |

Spin error in this table compares predicted and observed 100 ms rotation increments transformed into angular momentum with the same inferred inertia. The independent 120 Hz check appears below.

* The mean V46 minus V48 error after repeated impacts was 1.15° with a paired 95% interval of [−1.48°, 4.56°]. Five of eight worlds improved. The final-six-second difference was −5.16° [−11.77°, 1.86°].
* Repeated-impact angular momentum error decreased in all eight worlds by an average of 0.01294 mN·m·s [0.00905, 0.01717]. Removing the momentum loss changed this error by only −0.000016 mN·m·s. The ablations point to the memory filter as the main source of smoothing.
* The strong static control runs V46 for ten frames, then holds its last forecast. This control had lower spin error than V48 in every new world on repeated contacts. In rapid-turn windows V48 scored 0.7034 mN·m·s against 0.7001 for this control and 0.7083 for V46. A smoother trajectory can still miss the direction of an impact.
* Intervals use 10,000 paired percentile bootstrap draws of whole worlds with seed 18117. They describe sampling uncertainty on these worlds. Training seeds and individual frames do not increase the independent sample count.

### Historical replication

We also replayed P46BLIND, R42BLIND, H40BLIND, S38BLIND, F33EIGHT and F33CONFIRM. The [audit](../return_lab/long_score.py) checks the archived V46 and static-control scores per world before summarizing these 64 older simulations separately.

| Historical predictor | All poses ° | Repeated impacts ° | Final 6 s ° | Repeated spin error mN·m·s |
|---|---:|---:|---:|---:|
| Freeze V46 at 1 s | 93.46 | 90.36 | 106.10 | 0.08877 |
| V46 | 99.19 | 96.42 | 111.22 | 0.10793 |
| V48 | 97.80 | 95.11 | 108.98 | 0.09683 |

The historical V46 minus V48 difference on repeated impacts was 1.31° [0.19°, 2.46°]. This group improved in mean orientation as well. The new independent group regressed in overall and late orientation. A deployment decision still needs evidence that prediction can beat the one-second freeze control across new force sequences.

## What changed in the model

### V47 · Differentiable angular momentum

The [readout](../return_lab/long_train.py) estimates the inertia tensor for each body using the known compound geometry and the probe-derived mass. It sums the uniform cuboids' individual inertias and parallel-axis terms about the volume centroid. The off-diagonal products of inertia are retained.

For consecutive orientation matrices $R_0,R_1$, let $\phi$ be the principal rotation vector of $R_0^T R_1$. With $\Delta t=0.1$ s and the midpoint rotation $R_m = R_0\exp([\phi]_\times/2)$, the world-frame secant estimate is

$$
\widehat L = R_m I_{\rm body} \frac{\phi}{\Delta t}.
$$

This is a differentiable approximation to spin angular momentum about the center of mass. It cannot resolve within-bin reversals or recover rotations above π along the principal arc. Impact torques, friction and damping can change a body's momentum. The loss therefore compares the forecast with the recorded trajectory across each interval. It imposes no constant-spin condition on collisions.

* The frozen [V46 inputs](PASSAGE_LONG.md) contribute 44 features. Each expert adds three world-frame momentum components and their causal running means over the last ten bins. The running means start with zero history. Components use a 0.001 N·m·s scale and clip to ±4.
* A 24-unit GRU with 5,929 trainable parameters predicts a location on the physical experts' short rotation arc. Training retains the V45 failure weights and the full 72-second sequences. The packed data contain scene-level contacts, so training uses the closest pair as an approximation. Scoring uses the per-body impulses measured in Isaac Sim.
* The objective adds weighted absolute and incremental geodesic errors in radians plus 0.25 times the weighted norm of the momentum error divided by 0.001 N·m·s. The no-loss variant omits the last term during backpropagation. Both variants use identical features, ordering and validation criteria. The reset ablation removes the new GRU history and running means at inference while retaining the frozen V38 state and final filter.
* The verified V38 cache contains 192 training worlds and 24 validation worlds with four bodies each. Each fit uses six epochs of 180 AdamW updates at learning rate 0.001, batches of 128 tracks and 24-step truncated gradients. Hidden states carry across blocks. Three paired seeds and two objectives give **6,480 optimizer steps**. CPU fitting uses one PyTorch thread.
* Each epoch evaluates the complete validation tracks. Selection adds half the overall angle, half the repeated angle, the increment error and the scaled momentum term in matching loss units. Selected steps for seeds 48031, 48032 and 48033 were 540, 900 and 180 with the momentum loss and 360, 900 and 180 without it.

### V48 · How much recent rotation to retain

The [filter](../return_lab/long_memory.py) accumulates expert disagreement after the last accepted measurement. Each 100 ms interval contributes the capped squared half-angle separation scaled by 0.7 radians and the capped norm of the normalized momentum difference. Multiplying the sum by the interval length gives disagreement exposure $D$. It controls the weight on new estimates through $0.02+0.98\exp(-D/\tau)$. This multiplies the V46 proposal weight before sign-aligned quaternion interpolation. The resulting confidence is a heuristic and has no probability interpretation.

Calibration tested the original filter and decay scales of 1, 3, 6, 12 and 24 seconds on validation. To reduce the incentive for a nearly static predictor, the criterion used only absolute orientation error with weights of one half overall, one quarter on repeated contacts and one quarter over the last six seconds. The selected scale was 3 seconds. The original filter retention of 0.98 remains fixed across heads.

## Cross-check against 120 Hz velocities

The [velocity audit](../return_lab/long_rate.py) reconstructs $R I_{\rm body} R^T\omega$ at every logged physics tick and averages it by trapezoidal integration over each scored interval. The following exploratory reference uses the recorded mass only during evaluation. The inertia tensor comes from the cuboid model. Isaac Sim did not directly export angular momentum. The archive also reports a second check using the probe mass for both sides.

| Spin error mN·m·s | All increments | Repeated impacts | Rapid repeats |
|---|---:|---:|---:|
| Observed 10 Hz secant against 120 Hz reference | 0.00476 | 0.01218 | 0.07270 |
| Freeze V46 at 1 s | 0.03110 | 0.09496 | 0.69682 |
| V46 | 0.04480 | 0.11431 | 0.70531 |
| V48 | 0.03528 | 0.10171 | 0.70008 |

Even using the measured endpoint poses leaves a 0.07270 mN·m·s discrepancy for rapid repeated turns. This quantifies the combined limits of the 10 Hz approximation and inferred mass on the difficult subset.

## Fixed RGB-D schedules

The [camera audit](../return_lab/long_camera.py) reuses three archived groups of eight five-body worlds lasting 18 seconds each. Every method receives the same valid observation times. Predictions are scored through a boundary before using its measurement. A missed common observation locks the stream's previous rate. The adaptive row uses the frozen V46 allocation with 1,241 accepted bursts out of 1,272 scheduled. The fixed rates have different costs.

| Refresh | Hold observation ° | V46 ° | V48 ° | Hold after repeats ° | V46 after repeats ° | V48 after repeats ° |
|---|---:|---:|---:|---:|---:|---:|
| 1 Hz | 11.933 | 7.152 | 7.150 | 21.473 | 12.440 | 12.430 |
| Adaptive | 7.717 | 4.357 | 4.356 | 12.975 | 7.131 | 7.130 |
| 5 Hz | 4.178 | 2.381 | 2.381 | 7.435 | 4.722 | 4.721 |

The two dynamic heads perform almost identically under frequent resets. The large difference from holding the observation shows that predicting motion between measurements still matters on this task. The stationary control here retains each newly measured pose until the next accepted update.

## Reproduce

Use the [V46 environment](PASSAGE_LONG.md#reproduce). The first four commands test the implementation, recompute open-loop errors, check measured velocities and replay the archived camera streams.

```powershell
python -m unittest discover -s tests -p 'test_return_long*.py'
python -m return_lab.long_score reference/return/long
python -m return_lab.long_rate reference/return/long
python -m return_lab.long_camera reference/return/long
```

To recheck the frozen physical trajectories and all six fits, keep the prior reference archives and reuse a matching V38 cache or generate it on CUDA. Running the training audit also compares all selected weights and validation histories.

```powershell
python -m return_lab.long_blind reference/return/long
python -m sequence_lab.long_cache runs/r48-cache
python -m return_lab.long_score reference/return/long --retrain runs/r48-cache
python -m return_lab.long_memory runs/r48-cache reference/return/long
```

For a fresh run use the Isaac Sim launcher for the capture, then the training environment for the remaining commands. The output folder must be new.

```powershell
& C:/omninverse/python.bat object_generate.py --out runs/r48/data --splits r48blind --batch-size 8
python -m return_lab.long_blind runs/r48 --publish
python -m return_lab.long_train runs/r48-cache runs/r48
python -m return_lab.long_memory runs/r48-cache runs/r48 --publish
python -m return_lab.long_score runs/r48 --publish
python -m return_lab.long_rate runs/r48 --publish
python -m return_lab.long_camera runs/r48 --publish
python -m return_lab.long_figure runs/r48
```
