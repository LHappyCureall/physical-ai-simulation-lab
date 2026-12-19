# V33–V34 · Multi-fidelity contact prediction and Franka control

[中文](README.zh-CN.md) · [Scores](../reference/fidelity/scores/) · [Isaac Sim clip](../reference/fidelity/franka.mp4) · [Download RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/fidelity/replay.html)

**How far can a better predictor take the controller?** In the main experiment, V34 cut mean absolute error in the maximum displacement of two neighbors from **8.19 to 2.37 mm** for identical pushes. All 24 searches by the full controller finished within 57 ms. Only **one of 12** layouts met both task limits. We then tested wider verification and new terminal pushes in separate cohorts.

All measurements are from our local Isaac Sim 6.2.0-rc.14 setup with a simulated Franka Panda. PhysX supplies reference motion. CUDA on an RTX 4090 trains the model and optimizes action proposals. Six CPU workers verify the shortlisted trajectories. The open-loop, camera and robot experiments have distinct inputs and time scales.

## V34 controller

[![Overhead frames, forecast outlines, target errors and timing](../reference/fidelity/franka.png)](../reference/fidelity/scores/robot.json)

### From an image to a control decision

1. An initial RGB-D scan of separated pieces estimates the compound geometry. All controllers use a common probe, then receive poses reconstructed from overhead images and one measured hand impulse per stroke. The probe updates a distribution over target mass and friction. The planner receives no simulator poses or test materials.
2. The [V32 CUDA graph](../shooting_lab/shoot.py) optimizes 16 action queues in parallel for four iterations across five material hypotheses. It scores the original and optimized queues. The graph uses a planar stroke surrogate, continuity constraints, preconditioning and a shifted warm start. The next search anchors its continuation to the queue actually executed.
3. The [shortlist](../fidelity_lab/planner.py) retains the joint and target leaders, a low-disturbance option and the best initial seed. It fills unused places using cost and first-stroke diversity. Six finalists each receive five full 3D forecasts for one or two one-second strokes.
4. The [C++17 verifier](../fidelity_lab/contact.cpp) is a double-precision forward implementation for three bodies with up to seven box tiles each. It advances velocities, angular momentum and attitude at 60 Hz. It tests 15 separating axes for each retained tile pair, six face axes against the paddle and up to four witnesses per contact patch. A midpoint rotation step and paired angular impulses use the frozen V33 networks. Motion is assumed settled between strokes. This approximation can miss residual sliding. The training solver remains differentiable in PyTorch.
5. The contact solver minimizes the mass-normalized velocity increment penalty plus compliant Coulomb cone projection terms. A semismooth Newton step uses PCG, residual-dependent forcing and backtracking. The adaptive preconditioner selects three 6×6 Cholesky blocks if any within-body normalized Hessian off-diagonal exceeds 0.40 in magnitude. Otherwise it uses the diagonal. After 14 PCG iterations a direct 18×18 solve can rescue the linear step. The nonlinear stopping rule is ‖F‖ ≤ 10⁻⁸ + 10⁻⁶ ‖F₀‖ with a 24-iteration cap. Every tick, fallback and residual failure is counted.
6. Full adds 45% of the last measured XY innovation to forecasts, clipped to 6 mm for the target and 4 mm per neighbor. Innovations above 40 mm are discarded. The first search after the probe has no previous reviewed action. Ranking combines expected target error, placement cost, a 1.2× penalty for excess displacement CVaR above 20 mm and up to 9 mm for joint failure using linear ramps around the two task thresholds. These are soft penalties. Only the first stroke executes before the next visual update.

### Paired closed-loop test

The [primary experiment](../reference/fidelity/scores/robot.json) uses 12 matched layouts, six with target friction 0.187 and six with 0.477. Target mass spans 0.132–0.318 kg. The four policies each get three pushes including the probe. Success requires target XY miss ≤10 mm and displacement of **each** neighbor from reset ≤20 mm at **every push endpoint**. The archived peak over physics ticks is a separate measurement. All 576 expected RGB-D poses were recovered, with mean errors of 0.070 mm and 0.052°.

| Policy | Mean miss mm | Mean maximum endpoint drift mm | Breaches | Success | Search median / p95 / max ms |
|---|---:|---:|---:|---:|---:|
| Fast · V32 only | 18.22 | 30.70 | 8/12 | 1/12 | 12.20 / 21.73 / 25.40 |
| Fixed · V33 verification with diagonal PCG | 21.17 | 27.22 | 6/12 | 1/12 | 34.92 / 44.10 / 45.58 |
| Adaptive · switch preconditioner | 24.62 | 24.73 | 6/12 | 1/12 | 33.13 / 47.12 / 55.68 |
| Full · Adaptive plus online correction | 19.31 | 28.71 | 9/12 | 1/12 | 33.44 / 47.48 / 56.62 |

Each row has 24 post-probe searches. Wall time includes state-dependent material updates, queue generation, GPU synchronization, verification, ranking and construction of the logged decision. It excludes loading, setup, the shared probe, image processing and physical execution. Warmup took 647 and 895 ms for the two primary runs with the native library already built. The 200 ms target is a measured search budget on this machine. There is no hard real-time deadline guarantee.

Full changed 18 of 24 immediate actions relative to its fast proposal. Fixed and Adaptive needed 1,915,145 and 820,129 PCG iterations across 64,800 simulated ticks each, on their own trajectories. Full used block preconditioning for 227,596 of 268,705 Newton steps. All primary reviewed steps converged. Full's mean final miss was 1.09 mm higher than Fast with a paired 95% interval of [−6.71, 9.35] mm. The mean drift reduction was 2.00 mm [−7.18, 11.22]. These small samples do not establish a control improvement.

### Holding executed actions fixed

On the 24 searches where Full applied a push, the [scorer](../fidelity_lab/arm_score.py) retrieves the reduced model's forecast for that same command, even when its preferred action differed. It compares all three predictions to the subsequent PhysX endpoint. Drift refers to the larger of the neighbors' displacements from reset. The predictions use the visual reset and the labels use the physical reset.

| Forecast | Target XY error mm | Mean neighbor XY error mm | Maximum drift MAE mm |
|---|---:|---:|---:|
| Planar GPU model | 8.77 | 4.80 | 8.19 |
| 6-DOF verifier | 4.06 | 1.86 | 2.54 |
| Verifier plus online correction | 3.67 | 1.77 | 2.37 |

The five target material points understate uncertainty. Full's predicted RMS spread was 1.61 mm against 4.05 mm observed XY RMS. The soft risk term cannot protect against all modeling and actuation errors.

[192 independent paddle worlds](../reference/fidelity/scores/paddle.json) compare models on one-second commands following a separate identification probe. Only 19 worlds include object-object contact.

| Model | Target XY mm | Target yaw ° | Neighbor XY mm | Neighbor XY in 19 contact worlds mm |
|---|---:|---:|---:|---:|
| V31 PyTorch | 6.798 | 15.256 | 0.298 | 2.777 |
| V33 PyTorch | 6.792 | 15.254 | 0.299 | 2.764 |
| V32 planar | 8.420 | 17.981 | 0.426 | 3.687 |
| V33 native | 6.832 | 15.246 | 0.302 | 2.823 |

The native verifier reduces target XY error versus the planar model by 1.59 mm [0.87, 2.27]. The contact subset is too small to confirm a reduction there. PyTorch and native V33 differ on average by 0.088 mm and 0.095° across 576 body endpoints, with maxima of 4.24 mm and 3.27°. They have different stopping rules. All 11,520 native ticks converged. The V31 to V33 PyTorch difference alone was inconclusive.

### Independent follow-ups

In the primary test, Full had ten failures where no reviewed final stroke met both limits in the central prediction. One other failure had already exceeded the neighbor limit before the last push. We froze all weights and used fresh reset seeds for each subsequent test. Only Full and the listed variant ran in each follow-up.

- [Wide](../reference/fidelity/scores/followup.json) verifies 12 two-stroke queues and 24 one-stroke queues. Both searches cost 7,200 verifier ticks. One of 172,800 ticks ended above tolerance with residual 0.01046. The maximum search time was 71.14 ms. Full and Wide each lacked a predicted joint hit in ten final searches. The mean miss reduction of 1.07 mm has a paired 95% interval of [−5.45, 9.31].
- [Refit](../reference/fidelity/scores/refit.json) uses Full through the two-stroke search. In the final search, each of six verified nominal endpoints suggests a bounded XY correction to the paddle endpoint. We try the original approach and two offsets of ±12 mm. All 18 additions receive fresh five-point contact solves alongside the original six. We also charge the extra planar predictions to the timer.

| Fresh cohort | Policy | Mean miss mm | Mean max drift mm | Drift breaches | Success | Median / p95 / max ms |
|---|---|---:|---:|---:|---:|---:|
| Breadth | Full | 19.01 | 20.06 | 4/12 | 1/12 | 32.96 / 42.72 / 47.51 |
| Breadth | Wide | 17.94 | 20.10 | 3/12 | 0/12 | 58.32 / 68.98 / 71.14 |
| Terminal correction | Full | 26.03 | 17.99 | 4/12 | 0/12 | 28.81 / 43.23 / 45.95 |
| Terminal correction | Refit | 19.18 | 27.26 | 7/12 | 0/12 | 50.24 / 91.61 / 94.28 |

Refit selected an added stroke seven times. Mean miss fell by 6.85 mm [−0.41, 14.43] and mean maximum neighbor displacement increased by 9.27 mm [3.98, 15.13]. Three targets finished within 10 mm and all three exceeded the neighbor limit. There is no evidence to promote either follow-up over Full. For each study we ran the original controller again on the same reset parameters. Contacts and subsequent observations can differ between executions. Intervals resample 12 paired layouts 5,000 times.

The [terminal diagnosis](../reference/fidelity/scores/diagnosis.json) first marks success or an earlier breach. Among the remaining failures it distinguishes no joint hit in the reviewed central predictions, a predicted hit passed over by the risk objective, and a chosen hit that missed on execution. These labels do not establish that a solution outside the shortlist was impossible. Full lacked a predicted hit in 10, 10 and 9 layouts across the three studies. In particular, widening only the final selection cannot undo an earlier collision. A useful next test is to model how the **first post-probe approach angle** changes the set of reachable final poses, including clearance at each intermediate step. Keep the same success thresholds.

## V33 training and long-horizon evaluation

[![V33 impact windows and long-horizon comparisons](../reference/fidelity/dynamics.png)](../reference/fidelity/scores/)

[Two training runs](../fidelity_lab/train.py) start from [V31](../reference/shooting/model/weights.npz). They use the same 192 four-body, 72 s PhysX training worlds and 24 validation worlds from [V27](../reference/coupled/training/). Both train 2,567 of 3,519 parameters, freezing the two hidden layers of the spin head. Each run takes 1,440 optimizer steps. Forty-eight continuous streams traverse the archive twice, carrying state across 24-tick derivative truncations at 60 Hz. Each update adds 12 event-centered and 12 random crops. The crop mean has weight 1 and the stream mean has weight 0.06.

Both receive supervision at ticks 1, 3, 6, 12 and 24, with angular impulse and energy penalties. Full adds 0.22 times the smoothed relative SO(3) angle and 0.06 times the norm of integrated angular velocity error at ticks 3, 6, 12 and 24, weighted in proportion to elapsed time. Integration uses the trapezoidal rule in world coordinates. Control omits both added penalties. Selection uses 264 validation windows of 200 ms and minimizes the sum of mean mm, degrees and rad/s. [Full](../reference/fidelity/model/train.json) selects step 200 and [Control](../reference/fidelity/control/train.json) selects 500. Validation at this short horizon cannot select directly for long-term stability.

### Blind rollouts

The [forecaster](../fidelity_lab/predict.py) receives the initial state, geometry, a property probe and a prescribed force sequence. CPU PhysX references use 120 Hz, the recurrent PyTorch model runs at 60 Hz and the comparison samples at 10 Hz. The long-rollout solver uses the existing bounded V27 adaptive iteration schedule, separate from the tighter V34 forward verifier. Its residual counts, including unconverged steps, are stored [beside each prediction](../reference/fidelity/predictions/). No reference pose updates enter these trajectories.

Each cell reports mean position error in mm and mean SO(3) geodesic error in degrees across bodies, frames and worlds. Equal mix averages V31 and Full predictions at each sample using a chordal rotation mean, then applies support projection and overlap repair. This costs two independent rollouts and leaves both recurrent states unchanged.

| Split | V31 | Control | V33 Full | Equal mix |
|---|---:|---:|---:|---:|
| [48 × five bodies, 24 s](../reference/fidelity/scores/f33five.json) | 72.38 / 85.93 | 72.64 / 85.56 | 69.52 / 83.13 | 66.72 / 82.73 |
| [16 × eight bodies, 84 s](../reference/fidelity/scores/f33eight.json) | 108.21 / 105.09 | 105.39 / 103.85 | 104.42 / 103.51 | 99.66 / 101.63 |
| [16 × eight bodies, 84 s replication](../reference/fidelity/scores/f33confirm.json) | 108.88 / 97.96 | 96.40 / 98.23 | 100.57 / 101.24 | 99.19 / 97.00 |

Equal mix reduced mean position error against V31 by 5.66 [3.24, 8.43], 8.55 [4.35, 12.84] and 9.69 [3.37, 17.31] mm, respectively. Intervals use 10,000 paired world resamples. Full's rotation gain over Control was 2.43°, 0.33° and −3.01°. All three intervals include zero. The additional loss does not consistently solve open-loop drift.

In [96 local impact windows](../reference/fidelity/scores/local.json) initialized one 60 Hz step before the first or second event, the V31 / Control / Full rotation errors at 200 ms were 17.92° / 17.86° / 17.82°. At 400 ms they were 21.16° / 20.76° / 20.97°. Control minus Full at 400 ms was −0.21° [−0.70, 0.23]. The integrated spin discrepancy at 400 ms was 0.418 / 0.409 / 0.413 rad. This diagnostic is sensitive to rotation history even when angles wrap.

### Camera feedback

The [visual study](../reference/fidelity/scores/vision.json) uses eight five-body, 24 s scenes with scanned geometry and scheduled RGB-D bursts. It recovers 14,241 of 14,280 body poses and accepts 936 of 952 scene updates. The [online filter](../fidelity_lab/vision.py) scores the endpoint before using the next observation. It updates a per-body residual with gain 0.35, clipping inputs to 3 mm and 3°. It discards history on missing bursts or large changes. The robot uses a separate stroke-level XY correction.

| Visual method | Mean mm / ° | After second event mm / ° |
|---|---:|---:|
| V33 open with scanned geometry | 62.51 / 81.54 | 34.78 / 54.52 |
| V33 online at 1 Hz | 5.24 / 5.95 | 7.55 / 11.30 |
| V31 gated at 5 Hz | 1.34 / 1.47 | 1.33 / 1.63 |
| V33 raw at 5 Hz | 1.39 / 1.50 | 1.23 / 1.40 |
| V33 gated at 5 Hz | 1.34 / 1.48 | 1.30 / 1.67 |
| V33 online at 5 Hz | 1.33 / 1.46 | 1.31 / 1.68 |
| Four-branch ensemble at 5 Hz | 1.32 / 1.46 | 1.20 / 1.49 |

Frequent re-observation accounts for most of the difference. Online correction slightly improved the global mean while the second-event window worsened relative to the gated model. Calibrated on eight earlier S31FIVE worlds, nominal 90% bounds for 5 Hz online achieved 87.99% position and 91.08% angle coverage. These are empirical marginal rates on correlated samples.

## Reproduction

The run used Python 3.12, PyTorch 2.11.0+cu128, [world-model dependencies](../requirements-world.txt), g++ 16.2 and the local Isaac Sim launcher. Put a C++17-capable g++ on PATH for the verifier, including in the Kit environment. Its first call builds a local shared library in the ignored runs directory. The native library is forward-only. The repository contains the source and weights. No locally compiled library or SDK is distributed.

The [audit](../fidelity_lab/audit.py) checks 240 input and recording fingerprints, validation selection, archived trajectories, paddle comparisons, camera metrics and controller decisions. CPU checks reconstruct rankings from recorded proposals. The full audit additionally regenerates all open-loop frames and runs the controller from RGB-D inputs with CUDA. Results here were checked in separate per-study and per-model jobs. Timings always describe the recorded executions. Contact topology, camera sampling and exact iteration counts can depend on hardware, compiler and library versions.

```powershell
python -m unittest discover -s tests
python -m fidelity_lab.audit reference/fidelity
python -m fidelity_lab.audit reference/fidelity --full --gpu
python -m tools.fidelity_dynamics reference/fidelity
python -m tools.fidelity_franka_figure reference/fidelity
python -m tools.fidelity_replay reference/fidelity
```

### New capture

Keep the earlier reference inputs in place for V27 training, V31 initialization, S31FIVE calibration, the V32 planar model and the property encoder. Use a fresh destination. The generated scores are separate from the published captures. The two follow-ups use fresh seeds and should be interpreted separately from the primary comparison.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/fidelity-new'
python -m fidelity_lab.train reference/coupled/training "$dest/model"
python -m fidelity_lab.train reference/coupled/training "$dest/control" --control
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits f33five f33eight arm34test
& $kit -B -u "$PWD/object_generate.py" --out "$dest/confirm/data" --batch-size 16 --splits f33confirm
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --renders 6 --hz 5 --splits f33five
Copy-Item "$dest/camera/f33five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
python -m fidelity_lab.predict "$dest" --device cpu
& $kit -B -u "$PWD/fidelity_franka.py" --out "$dest/robot/low" --model "$dest/model/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/fidelity_franka.py" --out "$dest/robot/high" --model "$dest/model/weights.npz" --split high --renders 6
foreach ($split in 'low','high') {
    & $kit -B -u "$PWD/fidelity_check.py" --out "$dest/followup/$split" --model "$dest/model/weights.npz" --split $split --renders 6
    & $kit -B -u "$PWD/fidelity_refit.py" --out "$dest/refit/$split" --model "$dest/model/weights.npz" --split $split --renders 6
}
python -m fidelity_lab.report "$dest" --gpu
python -m fidelity_lab.audit "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
```
