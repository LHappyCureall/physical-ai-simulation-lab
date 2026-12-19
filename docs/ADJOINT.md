# V29–V30 · Contact dynamics and GPU control

[Overview](../README.md) · [中文](README.zh-CN.md) · [Scores](../reference/adjoint/scores/) · [Franka video](../reference/adjoint/franka.mp4) · [Download the offline replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/adjoint/replay.html)

**Question.** Can a contact model learn more accurate spin changes, then supply the action gradient for a Franka push fast enough to replan between strokes? These are independent simulated experiments. The benchmarks cover tumbling tile assemblies, rendered motion tracking and tabletop pushing. All three use the same V29 neural contact weights. They differ in sensing, scene constraints and control frequency.

## V29 training

Both runs use the [same V27 training shards](../reference/coupled/training/), with 192 four-body scenes of 72 s each and 24 validation scenes. The starting network is randomly initialized with seed 27028. This is a matched retraining study. V27 is a separate historical baseline. None of the new scene seeds enter training or checkpoint selection. The shapes come from the established held-out pool, so this tests new trajectories of previously studied test families.

- Each run takes 1,440 updates on an RTX 4090. Forty-eight streams advance through the complete training archive once. Another 48 crops per update mix random starts with contacts. The model carries position, attitude, velocity and spin angular momentum forward, detaching every 12 ticks. The differentiable horizon is 200 ms at 60 Hz.
- The [multiscale objective](../adjoint_lab/train.py) compares changes in position, world-frame rotation, velocity and angular velocity after 1, 3, 6 and 12 ticks. Rotations use the chordal error of relative matrices. The per-component weights are 1, 2, 0.10 and 0.012. Crop error carries unit weight and continuous-stream error carries weight 0.06.
- **Full** adds a weight of 10 on the error in each body's change in spin angular momentum about its center of mass. Both sides use the same probe-inferred inertia. Collisions can transfer angular momentum between bodies and the table.
- **Full** also adds 0.25 times the sum of positive scene energy residuals over individual ticks. The residual is the change in translational, rotational and gravitational energy minus external center-of-mass work. Summing across bodies before taking the positive part allows energy transfer. This is a soft penalty. Dissipation is allowed.
- **Control** drops both added terms together. This ablation estimates their combined effect. Comparing against V27 also changes the training horizon and supervision. The [full](../reference/adjoint/model/train.json) and [control](../reference/adjoint/control/train.json) checkpoints minimize the validation sum of mm, degrees and rad/s over 264 windows. They select updates 400 and 500 respectively. [CPU verification](../adjoint_lab/selection.py) reproduces all six selected component scores within 0.001.

### Contact diagnostics

[96 windows](../reference/adjoint/scores/local.json) cover the first two separated impacts in each of 48 worlds. Each starts two 120 Hz ticks before the event and rolls forward for 200 ms from a measured state. The reference angular impulse comes from measured attitude and angular velocity with probe-inferred inertia. The prediction uses the solver's integrated momentum. The table gives endpoint errors and two per-tick energy statistics.

| Model | Position mm | Rotation ° | Spin rad/s | Angular impulse µN·m·s | Work balance MAE mJ | Positive excess µJ |
|---|---:|---:|---:|---:|---:|---:|
| V27 | 10.54 | 18.23 | 1.941 | 247.8 | 27.23 | 3.20 |
| Control | 10.62 | 18.40 | 1.968 | 246.9 | 28.39 | 3.24 |
| Full | 10.48 | 18.11 | 1.925 | 248.9 | 25.47 | 2.69 |

The mean absolute error in signed work balance fell by 2.92 mJ against Control, with paired 95% interval [1.17, 4.89] mJ. The interval for angular impulse error includes zero. Reference positive excess averaged 0.11 µJ. The simulator records two 120 Hz substeps per model tick, so work quadrature itself contributes to mismatch. The physics loss does not establish conservation or eliminate drift.

### Long open loop

CPU PhysX TGS with CCD in Isaac Sim 6.2.0-rc.14 supplies the independent 120 Hz labels. Forecasts use only initial conditions, a separate identification probe, prescribed forces and shape geometry. The [recurrence](../adjoint_lab/predict.py) solves contacts at 60 Hz and saves poses at 10 Hz. No future states are used as inputs. Each cell below gives **mean XYZ error in mm / mean SO(3) error in degrees** across scenes, objects and times.

| Test | V27 | Control | Full | Equal mix |
|---|---:|---:|---:|---:|
| [48 × 5 bodies, 24 s](../reference/adjoint/scores/a29five.json) | 73.04 / 81.64 | 75.44 / 81.94 | 76.67 / 82.72 | 70.78 / 79.04 |
| [16 × 8 bodies, 84 s](../reference/adjoint/scores/a29eight.json) | 102.22 / 103.96 | 95.59 / 98.28 | 92.14 / 104.05 | 90.89 / 100.29 |
| [16 × 8 bodies, 84 s replication](../reference/adjoint/scores/a29confirm.json) | 103.29 / 103.89 | 105.14 / 101.37 | 97.93 / 107.02 | 92.62 / 103.72 |

**Equal mix** uses the frozen V27 and Full predictions with equal weights, a chordal rotation mean and geometric floor and pair correction. Both branches run independently. The mixed output never feeds back into either model. Its cost includes two predictions and repair. The Franka controller uses Full alone.

The replication uses seed 29408, collected after inspecting seed 29308 with unchanged checkpoints and readout. Compared with V27, Equal mix reduces 84 s position error by 11.33 mm [6.76, 16.03] and 10.67 mm [5.82, 15.22]. The corresponding angular gains are 3.67° [−0.31, 7.52] and 0.17° [−2.16, 2.54]. Full alone loses 3.13° on replication and regresses on both 24 s metrics. Intervals use 10,000 paired world resamples with no multiple-comparison correction.

The first 84 s cohort illustrates error accumulation. Full averages 71.04°, 95.54° and 100.77° over the next second after impacts 2, 8 and 12, reaching 113.70° over the last six seconds. Every scene in this cohort has all three windows. An event requires pair impulse above 0.001 N·s with at least 12 quiet 120 Hz ticks since the last one. The [scoring code](../adjoint_lab/score.py) reports eligible counts, full-window errors and a 10 Hz spin momentum proxy. The proxy aliases fast rotations. Use the 200 ms diagnostic above for direct angular impulse measurements.

![Open-loop decay and camera interventions](../reference/adjoint/dynamics.png)

### RGB-D feedback

The [camera experiment](../reference/adjoint/scores/vision.json) covers eight 24 s scenes from the five-body set. An initial scan supplies tile layouts. Three RGB-D frames at offsets −3, −1 and 0 ticks supply pose and twist at each update. A rejected burst continues the current prediction. The 5 Hz schedule accepts 944 of 952 updates and the 1 Hz subsample accepts 182 of 184. The [feedback rule](../adjoint_lab/vision.py) subtracts predicted drive and gravity contributions, then requires both a velocity discrepancy above 0.03 m/s and a spin discrepancy above 0.65 rad/s to trigger an impact correction. A separate flight correction handles expected acceleration lag.

| Feedback rule | 1 Hz after impact 2, mm / ° | 5 Hz after impact 2, mm / ° |
|---|---:|---:|
| Hold last observation | 50.22 / 20.36 | 13.09 / 4.70 |
| V27 restart | 8.26 / 12.96 | 2.03 / 3.14 |
| V27 plus V28 spin | 8.27 / 13.00 | 2.01 / 3.12 |
| Full restart | 8.85 / 14.94 | 1.90 / 3.11 |
| Full plus V28 spin | 8.85 / 14.87 | 1.89 / 3.09 |
| Full plus motion gate | 8.66 / 14.78 | 1.76 / 3.02 |

Full without updates scores 44.51 mm / 59.00° on the same one-second windows. Update frequency matters more than the choice of correction. At 1 Hz the earlier V27 restart still leads the new method. The [offline viewer](../reference/adjoint/replay.html) compares the same trajectories and observation times. Open the downloaded HTML locally.

### Transfer to a moving tool

The [96 independent one-second paddle tests](../reference/adjoint/scores/arm30test.json) use a separate probe for material identification. Across all objects and frames, V27 averages 1.91 mm / 3.67° and Full 1.96 mm / 3.67°. In the nine trials with object-to-object impact, final target error rises from 4.56 mm / 13.23° to 5.87 mm / 13.40°. This is a small subset. The actuated Franka tests below measure real simulated execution under replanning.

## V30 online MPC

The [planner](../adjoint_lab/planner.py) runs inside a headless Isaac Sim session. A shared identification push precedes up to two further pushes. At each decision, Franka uses RGB-D poses and measured normal hand impulse from completed strokes. A 49-point mass and friction posterior supplies five weighted material hypotheses for the target. The planner searches up to 20 first strokes, retains up to four prefixes and evaluates up to five continuations per prefix. It executes only the first stroke and senses again.

The CPU and GPU searches use the same V29 weights, beam, terminal scoring and adaptive block Newton–PCG solver. **Target** omits neighbor penalties. **Joint** minimizes expected target error, neighbor placement cost and 1.2 times the positive excess of 80% CVaR above 20 mm. The risk variable is the largest displacement of either neighbor at any predicted stroke endpoint relative to its initial pose. The controller may incur slack. Actual peak drift during motion is reported separately.

### Differentiating contact

The [GPU implementation](../adjoint_lab/gpu.py) uses a double-precision CUDA graph for one 60 Hz step, with 20 candidates × 5 hypotheses. Padded lanes are ignored by scoring. The graph retains state on the device across steps. Search bookkeeping, property estimation, trajectory scoring and action selection run on the host. PhysX supplies the measured trajectories independently.

1. Record the four state tensors along the beam. Reverse only the leading joint queue, across both strokes when applicable. A second graph recomputes a tick for five hypotheses and applies its vector-Jacobian product.
2. For an implicit root $F(x,θ)=0$, solve $F_x^T λ=∂J/∂x$ with the [contact adjoint](../coupled_lab/solver.py) and accumulate $-F_θ^T λ$. The gradient is local to the approximate root, contact choices and active sets. Velocity and momentum reset between settled strokes. Position and orientation pass through.
3. Differentiate the half-cosine tool motion and lift through all 60 ticks per stroke. The local surrogate freezes discrete neighbor assignments and clearance. Backpropagate target distance, placement error and the active risk tail. Approach X stays fixed.
4. Project one normalized descent direction onto workspace, lateral travel and duration bounds. Evaluate up to five step sizes in parallel. Rerank by the original nonlinear objective, including clearance and fresh assignments. Retain the original winner if no proposal improves its cost. Model gain is a prediction. Only one command is executed.

[Derivative tests](../tests/test_adjoint_cuda.py) check the path and terminal loss with finite differences and compare the graph adjoint with a separate 60-step eager autograd tape. Switching contacts and the inexact Newton solve limit the accuracy of the local derivative. The nonlinear check matters at those boundaries.

### Franka results

All four policies ran on the same 12 layouts, with six low-friction and six high-friction targets (μ = 0.187 and 0.477, seeds 30062 and 30063). The 240 Hz simulated Franka follows continuous stroke parameters. Its contact and tracking can differ from forecasts using a kinematic paddle. Franka updates from RGB-D after each stroke. The 5 Hz motion experiment above is separate. All 573 expected body poses were recovered. The initial action matched across policies on every layout.

**Success** requires target error ≤ 10 mm and both neighbors within 20 mm of their initial positions at every push endpoint. Drift below is the mean over layouts of the largest endpoint displacement. The [robot score](../reference/adjoint/scores/robot.json) retains early stops, full-rate peaks, output hypotheses and calibration statistics.

| Policy | Mean miss mm | Target within 10 mm | Drift mm | Drift over 20 mm | Success |
|---|---:|---:|---:|---:|---:|
| CPU Joint | 18.84 | 4/12 | 24.06 | 8/12 | 2/12 |
| GPU Target | 9.84 | 8/12 | 39.27 | 10/12 | 2/12 |
| GPU Joint | 17.58 | 5/12 | 23.89 | 6/12 | 3/12 |
| GPU Joint + adjoint | 19.58 | 5/12 | 22.62 | 8/12 | 3/12 |

Compared with GPU Target, GPU Joint reduced drift by 15.38 mm [9.01, 22.28] and increased miss by 7.74 mm [2.13, 14.24]. Intervals use 5,000 paired layout resamples. The CPU and GPU share the planning rule. Numerical feature ties and independently executed contacts can produce distinct actions.

**The optimizer improves the model score more reliably than the executed outcome.** It changed 21 of 23 first actions, reducing the predicted joint cost by an average 2.41 mm-equivalent at the same observations. Predicted tail drift rose on six decisions. In separate executions against GPU Joint, the mean miss increased 2.00 mm [−1.16, 5.88] and mean drift fell 1.27 mm [−1.89, 4.56]. Both policies succeeded in three layouts. On the adjoint controller's 23 post-probe pushes, target spread predicted 1.67 mm RMS versus 7.47 mm observed error. The five material hypotheses understate execution uncertainty. A plausible next experiment would calibrate action-dependent uncertainty on separate layouts before allowing a continuous update.

![Twelve matched layouts and the first adjoint trial](../reference/adjoint/franka.png)

The [video](../reference/adjoint/franka.mp4) shows L00, the first low-friction adjoint trial. The target finishes 8.21 mm from the goal while the largest neighbor endpoint displacement reaches 21.74 mm. This counts as a failure.

### Wall-clock budget

The [timing audit](../reference/adjoint/scores/budget.json) measures actual searches, including posterior inference, graph replay, device synchronization and host scoring. It excludes probes, one early stop, setup, image processing and actuation. Thresholds are retrospective latency checks. No run was interrupted to meet them.

| Policy | Searches | Median s | p95 s | ≤ 0.5 s | ≤ 1 s | ≤ 2 s |
|---|---:|---:|---:|---:|---:|---:|
| CPU Joint | 24 | 4.704 | 7.543 | 0 | 0 | 0 |
| GPU Target | 24 | 0.716 | 1.549 | 6 | 18 | 24 |
| GPU Joint | 24 | 0.788 | 1.491 | 6 | 17 | 24 |
| GPU Joint + adjoint | 23 | 2.479 | 4.932 | 0 | 1 | 7 |

GPU Joint gives a **5.97× ratio of median planning times** relative to CPU Joint. One-stroke and two-stroke median searches take 0.498 s and 1.009 s on GPU Joint, increasing to 1.572 s and 3.282 s with refinement. Model load takes 8–10 ms and CUDA preparation takes 1.34–1.49 s per session. The plot includes the single early stop and separates first calls per horizon and cohort from warm calls. The computer was shared with other work and runs used fixed policy order. These measurements support stepwise replanning in simulation. They establish no hard real-time bound. For this benchmark, GPU Joint offers the best balance of latency, joint success and budget breaches.

## Reproduction

The published runs used Python 3.12, PyTorch 2.11.0+cu128 and an RTX 4090. Use [requirements-world.txt](../requirements-world.txt) for analysis, with CUDA-enabled PyTorch for GPU tests, training and online planning. Isaac Sim uses its own launcher and the existing local Panda assets. Kit caches and robot assets stay local.

The default [audit](../adjoint_lab/audit.py) checks 138 source fingerprints, validates checkpoints, regenerates the first 100 ms of each forecast, recomputes scores, replays CPU actions and checks the GPU decisions against their recorded proposals and gradients. Add `--full` to regenerate the full CPU forecasts. Add `--gpu` to recompute GPU candidates and derivatives from the pre-action observations on matching hardware. The timings are measured during capture. Replaying the decisions verifies the stored summaries, without replacing latency measurements. Floating-point differences can accumulate across long contact sequences.

```powershell
python -m unittest discover -s tests
python -m adjoint_lab.audit reference/adjoint --full --gpu
python -m tools.adjoint_dynamics reference/adjoint
python -m tools.adjoint_franka_figure reference/adjoint
python -m tools.adjoint_replay reference/adjoint
```

Use a fresh destination to repeat the study. Training is pinned to the archived V27 shards. All new trajectory seeds are in [the protocol](../object_lab/protocol.py). The replication has a separate capture manifest.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/adjoint-new'
python -m adjoint_lab.train reference/coupled/training "$dest/model"
python -m adjoint_lab.train reference/coupled/training "$dest/control" --control
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits a29five a29eight arm30test
& $kit -B -u "$PWD/object_generate.py" --out "$dest/confirm/data" --batch-size 16 --splits a29confirm
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --renders 6 --hz 5 --splits a29five
Copy-Item "$dest/camera/a29five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
python -m adjoint_lab.predict "$dest" --device cpu
& $kit -B -u "$PWD/adjoint_franka.py" --out "$dest/robot/low" --model "$dest/model/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/adjoint_franka.py" --out "$dest/robot/high" --model "$dest/model/weights.npz" --split high --renders 6
python -m adjoint_lab.report "$dest" --gpu
python -m adjoint_lab.audit "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
```
