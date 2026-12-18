# V25–V26 | Implicit contact, forecast uncertainty and risk-constrained MPC

[中文实验摘要](README.zh-CN.md) · [Code](../implicit_lab/) · [All scores](../reference/implicit/scores/) · [Download the offline replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/implicit/replay.html) · [Franka](../reference/implicit/franka.mp4) · [Guarded Franka](../reference/implicit/guard.mp4)

**The clearest gain is at a known collision start.** At 200 ms the adaptive solver cut mean rotation error by 18.4% against the explicit V23 checkpoint. Over 72 s the hybrid ensemble beat the V24 hybrid by 1.86° on average, yet the last six seconds still averaged 114.31°. The most useful source of long-run accuracy was a fresh observation.

**Predicted risk underestimated real displacement in the simulator.** Across 12 matched layouts, the CVaR policy missed the neighbor-motion budget in all 12. A conservative intervention avoided breaches on 12 new layouts but stopped early in nine. Neither policy met both objectives in any layout. The two experiments use separate initial conditions.

![Impact windows, open-loop forecasts, camera restarts and calibration](../reference/implicit/summary.png)

## Experiment design

[Isaac Sim captures](../reference/implicit/data/manifest.json) use 6.2.0-rc.14, CPU PhysX TGS at 120 Hz, CCD and prescribed forces. [The protocol](../object_lab/protocol.py) gives the same commands to every predictor in a comparison. The initial state includes position, XYZW quaternion, linear velocity and spin. A separate one-second surface probe supplies commanded impulse and seven displacement samples to the frozen V21 property encoder. Shapes for the free-body tests are supplied as centered tile offsets. Only the vision and robot tracks infer those offsets from RGB-D.

| Split | Worlds × bodies | Seconds each | Seed | Role |
|---|---:|---:|---:|---|
| i25train | 192 × 4 | 60 | 25104 | 58 training footprints |
| i25val | 24 × 4 | 60 | 25204 | Checkpoint selection |
| i25cal | 20 × 6 | 60 | 25206 | Uncertainty calibration only |
| i25five | 48 × 5 | 18 | 25305 | Open loop, local impacts, first eight worlds rendered |
| i25eight | 16 × 8 | 72 | 25308 | Longer horizon and more bodies |

The seeds and trajectories are disjoint. Calibration and tests share shapes from the same eight held-out footprints used in earlier releases. Calibration therefore tests transfer across object counts and durations with overlapping shapes. The eight rendered worlds are a subset of the five-body test. Free-body training and Franka execution are separate experiments.

### Differentiable multipoint solve

[The engine](../implicit_lab/engine.py) carries translation, rotation, velocity and world angular momentum. The [contact manifold](../recursive_lab/manifold.py) keeps four floor corners per body and four tile pairs per object pair, checking 15 separating axes per tile pair. A shared 2,516-parameter network adjusts friction, restitution, inverse compliance and the bias from tangential slip. The body-frame inertia factor uses the planar tile compounds’ block structure. A midpoint rotation update, a rest heuristic and floor and wall bounds follow the contact solve.

For a mass-normalized velocity change `x`, contact Jacobian times the inverse mass factor `B`, biased free point velocities `u` and nonnegative inverse compliance `w`, the [solver](../implicit_lab/solver.py) uses the compliant potential

```text
E(x) = ||x||² / 2 + Σ w_c ||P_c(-u_c - B_c x)||² / 2
j_c  = w_c P_c(-u_c - B_c x)
F(x) = x - Bᵀ j
H    = I + Bᵀ diag(w_c DP_c) B
```

`P` is Euclidean projection onto the Coulomb cone. The normal bias uses a lagged slip correction. Contact is implicit in the corrected point velocity, while geometry and active features come from the beginning of each step. Compliance, discrete feature selection and clamping limit hard-contact accuracy.

* The forward pass assembles a small 6N by 6N system per world, batches worlds on the GPU and uses three semismooth Newton iterations with five Jacobi-preconditioned CG iterations each. A parallel line search tries 1, 1/2, 1/4 and 0. This implementation uses dense matrices for up to eight bodies.
* The backward pass solves the transposed stationarity system by batched Cholesky and differentiates `F` at fixed `x`. It approximates the implicit derivative when the forward budget leaves a residual. Active-set changes can make the gradient sensitive to the iteration budget. [Finite differences](../tests/test_implicit_solver.py) cover smooth, converged cases. Gradients run through the PyTorch model. PhysX supplies the training targets.
* A 60 Hz interval splits into two 120 Hz steps if any body's speed plus 55 mm times spin magnitude plus the largest commanded acceleration divided by 60 exceeds 0.62 m/s. Otherwise the two forces are averaged. The decision uses predicted state and known forces. Both branches execute in masked dense batches, so accepted step counts measure physical resolution only.

### Training

[Three independent runs](../implicit_lab/train.py) used a GeForce RTX 4090, PyTorch 2.11.0+cu128 and 2,400 optimizer updates each. At each update 48 continuous streams advance six ticks at 60 Hz alongside 80 short crops, half sampled around impacts. Each stream carries predicted state for a full 60 seconds, with gradients truncated every 100 ms. The carried loss has weight 0.06 relative to the short-crop loss. One run covers the 192 continuous worlds once. Adaptive stepping is evaluated at inference.

The selection criterion adds position in mm, SO(3) angle in degrees and spin in rad/s at 200 ms over 24 initial states and 240 event windows from validation. The test data never select a checkpoint.

| Seed and history | Selected update | Position (mm) | Angle (°) | Spin (rad/s) |
|---|---:|---:|---:|---:|
| [25026](../reference/implicit/model/train.json) | 2,400 | 4.786 | 8.057 | 1.496 |
| [25027](../reference/implicit/seed7/train.json) | 2,400 | 4.782 | 8.135 | 1.494 |
| [25028](../reference/implicit/seed8/train.json) | 960 | 4.722 | 8.042 | 1.530 |

## Impact and horizon ablations

[Local replay](../reference/implicit/scores/local.json) starts once two 120 Hz ticks before the first and second impact in each of 48 worlds. The table gives error 200 ms **from initialization**. A new impact requires a scene impulse above 0.001 N s following at least 12 quiet ticks. A solve misses the residual target if `||F(x)|| / max(||F(0)||, 1e-6) > 0.01`.

| Solver | mm | Degrees | Missed residual target / accepted solves |
|---|---:|---:|---:|
| V23 explicit, frozen weights | 15.38 | 23.48 | — |
| V25 fixed 60 Hz, no preconditioner | 11.04 | 19.95 | 535 / 1,152 |
| V25 fixed 60 Hz, Jacobi PCG | 11.34 | 19.60 | 354 / 1,152 |
| Fixed 60 Hz, 7 Newton × 10 PCG | 10.84 | 19.47 | 14 / 1,152 |
| Uniform 120 Hz | 10.20 | 19.33 | 412 / 2,304 |
| Adaptive 60/120 Hz | 10.17 | 19.16 | 398 / 1,899 |

On the 96 identical first systems, preconditioning reduced misses from 23 to 18. Later systems differ as trajectories diverge. Adaptation refined 747 of 1,152 intervals. All implicit rows here use the same 25026 weights. V23 and V25 also differ in training data and parameterization, so the version-to-version comparison does not isolate the numerical solver alone.

### Open loop

The [archived forecasts](../reference/implicit/predictions/) start at time zero and receive no further observations. Each cell below averages all bodies and 10 Hz samples, with the second impact scored over the next second. [Five-body details](../reference/implicit/scores/i25five.json) and [eight-body details](../reference/implicit/scores/i25eight.json) include per-world errors and later contacts.

| Method | 5 bodies, 18 s (mm / °) | Second (°) | 8 bodies, 72 s (mm / °) | Second (°) |
|---|---:|---:|---:|---:|
| V21 graph model | 88.09 / 87.47 | 75.50 | 110.65 / 102.61 | 81.80 |
| V23 explicit | 79.60 / 83.57 | 68.86 | 120.94 / 108.23 | 78.05 |
| V24 hybrid | 70.09 / 80.21 | 66.85 | 102.33 / 100.70 | 74.63 |
| Implicit fixed 60 Hz | 69.52 / 76.66 | 62.65 | 98.38 / 100.65 | 72.83 |
| Adaptive, contact network off | 64.07 / 79.84 | 63.53 | 92.08 / 97.31 | 72.58 |
| Adaptive, seed 25026 | 67.92 / 81.91 | 65.58 | 97.80 / 102.90 | 74.30 |
| Three adaptive models, raw mean | 60.56 / 77.00 | 60.96 | 83.92 / 98.08 | 69.79 |
| Single adaptive hybrid | 63.61 / 79.40 | 64.19 | 98.82 / 100.10 | 72.10 |
| Three-model hybrid | 60.79 / 76.40 | 60.61 | 97.09 / 98.84 | 68.37 |

The [readout](../implicit_lab/score.py) averages positions and takes the dominant eigenvector of summed quaternion outer products. Hybrids retain V24's 24 s exponential decay toward V21, shortest-arc interpolation, arena projection and positional tile separation. Only the readout is repaired. On the eight-body test the hybrid still has one pair deeper than 5 mm in 32,256 sampled pair checks. Raw averaging can superpose incompatible outcomes. Disabling the contact network gives the smallest mean eight-body rotation error here. The single learned adaptive model loses angular accuracy against fixed stepping on both long tests.

Paired bootstrap with 10,000 world resamples gives a V24 to three-model hybrid gain of 1.86° [0.36, 3.39] and 5.24 mm [2.54, 7.73] over 72 s. The second-impact gain of 6.26° has a wider interval [−2.51, 14.90]. By impact 12 the gain is only 0.09° [−3.41, 3.61]. These are descriptive 95% intervals over worlds, with no correction for multiple comparisons.

## Long-horizon uncertainty

[Calibration scores and all block bounds](../reference/implicit/scores/uncertainty.json) measure the mean error of the **three-model hybrid** in a single six-second block of one world. Each block averages 60 output frames and all bodies. A bound on this mean can hide a large individual error.

For each horizon, divide the measured block error by 10 mm or 10° plus the RMS deviation of the three raw adaptive forecasts from their ensemble mean in that block. Use the 19th smallest ratio among 20 calibration worlds, the rank given by `ceil(0.90 × 21)`. Multiply this constant by test-time dispersion plus the same floor. Beyond 60 s freeze the last calibrated multiplier. The horizon-only baseline uses unit scale in calibration and testing.

| Test | Scale | XYZ covered | Mean upper (mm) | Rotation covered | Mean upper (°) |
|---|---|---:|---:|---:|---:|
| 5 bodies | Horizon only | 140/144 | 108.06 | 124/144 | 97.48 |
| 5 bodies | Three-seed spread | 123/144 | 104.11 | 117/144 | 110.50 |
| 8 bodies | Horizon only | 177/192 | 136.03 | 178/192 | 121.13 |
| 8 bodies | Three-seed spread | 183/192 | 202.97 | 186/192 | 134.93 |

Nominal coverage is 90%. For angles the spread-based bound covers **81.25%** of five-body blocks and **96.88%** of eight-body blocks. In the extrapolated 60–72 s band it covers 31/32, with a mean upper bound of 147.57°. The time-only baseline gives narrower angular bounds in both tests. Changing object count and horizon breaks the exchangeability assumption needed for a coverage guarantee. Blocks from one world also share error history. These bounds have no direct role in the arm's displacement constraint.

## RGB-D feedback

The [RGB-D archive](../reference/implicit/data/atlas.json) contains eight 18 s worlds with 704 px tiles. Five colored objects have distinct outlines. An upright reference scan supplies template geometry. Each burst ends at the update time and contains frames from the current tick and two earlier ticks (offsets −3, −1, 0). The tracker accepts a full world only when all poses pass. Across 712 scheduled 5 Hz bursts, 686 were accepted. The 1 Hz subset accepted 131/136. Failed updates stay in the denominator.

The [feedback model](../implicit_lab/vision.py) predicts from observed poses and estimated twists. The V25 branch runs for up to one second after each start. A longer outage falls back to the archived explicit predictor until the next valid burst. For weighted fusion, previous accepted innovations update per-object gains separately for translation and rotation with a 0.25 smoothing factor. A new observation affects subsequent predictions only.

| Method | Mean mm / ° | Mean mm / ° in the second-impact window |
|---|---:|---:|
| V25 open loop on this subset | 61.51 / 71.59 | 46.00 / 57.72 |
| V24 feedback, 5 Hz | 2.39 / 3.43 | 2.44 / 5.96 |
| V25 direct restarts, 1 Hz | 6.34 / 7.92 | 4.29 / 14.15 |
| V25 direct restarts, 5 Hz | 1.67 / 2.79 | 1.53 / 4.17 |
| Equal blend, 5 Hz | 2.05 / 3.36 | 2.01 / 5.86 |
| V26 weighted blend, 5 Hz | 2.01 / 3.36 | 1.98 / 5.86 |

Direct V25 restarts outperform both blends in this [recorded visual test](../reference/implicit/scores/vision.json). The tracker uses calibrated views and color separation in simulation. Open the downloaded [HTML replay](../reference/implicit/replay.html) locally to compare individual predictions with recorded poses.

## Franka

![Four policies on identical layouts with final errors and maximum neighbor displacement](../reference/implicit/franka.png)

The [primary study](../reference/implicit/scores/robot.json) used 12 layouts (seeds 26062/26063), target mass 132–318 g and friction 0.187 or 0.477. A joint-driven simulated Panda has three pushes at 240 Hz. After a shared probe it receives RGB-D poses and one scalar hand impulse per push. The planner updates the target material posterior and executes only the first action from each new solution.

[Scenario MPC](../implicit_lab/planner.py) scores up to 12 queues with 49 weighted mass/friction hypotheses. V22 supplies the search and the frozen V21 graph model forecasts push outcomes. The V24 comparison uses its own learned recursive reranker. V25's implicit solver runs in the free-body and camera experiments. It currently has no arm contact input for online rollouts. The arm's uncertainty is a target-material posterior, separate from free-body ensemble dispersion.

For each scenario, risk is the largest XY displacement of either neighbor from reset over the remaining push endpoints. Compute CVaR at 0.8 as the posterior mean of the worst 20%, taking fractional probability at ties. Minimize expected cost subject to a 20 mm bound, keeping an eligible incumbent within a small cost margin. When no shortlisted queue qualifies, choose the one with minimum predicted CVaR. A development pilot with a 39 mm limit and a 26 mm replay did not change the decisions. We chose a 20 mm task limit before the primary test by reserving 6 mm inside the 26 mm tile pitch.

| Controller | Goal error (mm) | Within 10 mm | Mean max neighbor endpoint (mm) | Peak over 20 mm | Both endpoint criteria |
|---|---:|---:|---:|---:|---:|
| V22 | 9.01 | 7/12 | 49.56 | 12/12 | 0/12 |
| V24 | 8.27 | 6/12 | 50.63 | 12/12 | 0/12 |
| Expected cost | 8.63 | 8/12 | 47.05 | 11/12 | 1/12 |
| CVaR | 13.52 | 2/12 | 43.10 | 12/12 | 0/12 |

CVaR changed the immediate push in 12 of 24 comparisons at the same observations. Eleven decisions had no eligible queue. The mean predicted probability of a breach at the next endpoint was 29.2%, while 15/24 endpoints breached. The forecast varies target properties only. Neighbor properties, model errors and future replanning are additional sources of uncertainty. Mean goal error rose by 4.89 mm versus expected cost (paired 95% interval 2.02–8.13 mm). All 576 recorded visual poses were recovered. The table counts breaches over all 240 Hz samples. Endpoint and peak counts agreed in this study.

### Follow-up after the regression

On **12 additional layouts** (seeds 26072/26073), a [geometric screen](../implicit_lab/guard.py) checks nine interpolated target poses against observed stationary neighbors. It reserves 4 mm of the displacement budget, asks for at least 2 mm of predicted progress, tries up to seven shorter pushes and otherwise stops. The first probe is unchanged. Shortened pushes are screened at the current point estimate. They have no independent CVaR guarantee.

| Policy | Goal error (mm) | Mean peak displacement (mm) | Over 20 mm | Early stops | Both criteria |
|---|---:|---:|---:|---:|---:|
| V24 | 10.40 | 53.21 | 12/12 | 0/12 | 0/12 |
| CVaR | 17.15 | 46.57 | 12/12 | 0/12 | 0/12 |
| CVaR + screen | 81.23 | 0.72 | 0/12 | 9/12 | 0/12 |

[All 36 executions](../reference/implicit/scores/guard.json) include the stops. The screen shortened 12 strokes and stopped nine times, with no nominal stroke accepted after probing. A 63.89 mm average reduction in goal distance left every target outside tolerance. Compare [the primary video](../reference/implicit/franka.mp4) and [the guarded video](../reference/implicit/guard.mp4) as separate examples on different layouts.

A [post-hoc geometry check](../reference/implicit/scores/geometry.json) searched 25 centers inside the 10 mm goal disk and 180 yaw angles per center. With both neighbors fixed, 5/12 primary layouts and 0/12 follow-up layouts had a non-overlapping sample. A hypothetical 10 mm outward translation of the nearest neighbor raised each count to 7/12. At 19.99 mm the counts were 9/12 and 8/12. This finite screen cannot prove infeasibility or dynamic reachability. A useful next test would plan controlled neighbor motion as part of the action sequence and score joint success on fresh layouts.

## Reproduction

Use Python 3.12 with [requirements-world.txt](../requirements-world.txt) for analysis. Keep the simulator in its own Python environment. From the repository root in PowerShell, verify the published files without starting Isaac Sim.

```powershell
python -m unittest discover -s tests
python -m implicit_lab.audit reference/implicit
python tools/implicit_summary.py reference/implicit
python tools/implicit_figure.py reference/implicit
python tools/implicit_replay.py reference/implicit
```

[The audit](../implicit_lab/audit.py) verifies [200 input fingerprints](../reference/implicit/sources.json), training shards, checkpoint selection and CPU validation. It checks the first 100 ms of each archived method on CPU and recomputes all eight score files, including visual restarts, pose tracking, planning choices and observed drift. Raw 120 Hz training captures and studio JPEGs remain local. Training shards retain 60 Hz trajectories, averaged forces, contact flags and probe codes.

For a full forecast replay, run `python -m implicit_lab.audit reference/implicit --keys forecasts --full-cuda` on matching hardware and software. The 17 archived method/split trajectories were replayed on the training machine. Long contact sequences can diverge across hardware, kernels and library versions. Use the stored forecasts for portable rescoring. [The repository verifier](../run.ps1) also runs the CPU audit.

### New data and training

Use an empty destination. For training only, point the three training commands at `reference/implicit/training` to reuse the published data. The frozen V21 and V23 checkpoints are in the repository. Save new output separately from the published hashes.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/implicit-new'
$baseline = Join-Path $PWD 'reference/recursive/model/weights.npz'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/raw" --batch-size 48 --splits i25val i25train
python -m recursive_lab.pack "$dest/raw" "$dest/training" --keys i25train i25val
python -m implicit_lab.train "$dest/training" "$dest/model" --steps 2400 --seed 25026
python -m implicit_lab.train "$dest/training" "$dest/seed7" --steps 2400 --seed 25027
python -m implicit_lab.train "$dest/training" "$dest/seed8" --steps 2400 --seed 25028
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits i25five i25eight i25cal
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --splits i25five --renders 6 --hz 5
Copy-Item "$dest/camera/i25five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
python -m implicit_lab.predict "$dest" --device cuda
& $kit -B -u "$PWD/implicit_franka.py" --out "$dest/robot/low" --model $baseline --split low --renders 6 --studio
& $kit -B -u "$PWD/implicit_franka.py" --out "$dest/robot/high" --model $baseline --split high --renders 6
& $kit -B -u "$PWD/guarded_franka.py" --out "$dest/guard/low" --model $baseline --split low --renders 6 --studio
& $kit -B -u "$PWD/guarded_franka.py" --out "$dest/guard/high" --model $baseline --split high --renders 6
python -m implicit_lab.score "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
ffmpeg -framerate 15 -i "$dest/guard/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/guard.mp4"
```
