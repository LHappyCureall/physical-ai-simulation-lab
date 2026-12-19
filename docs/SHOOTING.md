# V31–V32 · Learning rotation and planning under a time budget

[中文介绍](README.zh-CN.md) · [Scores](../reference/shooting/scores/) · [Franka video](../reference/shooting/franka.mp4) · [Download the RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/shooting/replay.html)

**The 200 ms planning target was met using a reduced planar model.** The complete V32 policy made 24 searches in each of two independent Isaac Sim experiments. Its worst measured search took 25.70 ms. The reduction came at a cost. Given the same 24 executed commands in the first experiment, V31's full rigid-body solver predicted maximum neighbor displacement with 4.05 mm mean absolute error. The reduced model missed by 14.29 mm. The resulting controller disturbed nearby objects more often than the V30 baseline.

These are simulation results. The endpoints, image bursts, contact impulses and actual joint trajectories come from Isaac Sim 6.2.0-rc.14. PhysX produces reference motion. PyTorch on an RTX 4090 trains the contact model and runs the online trajectory search. The V31 6-DOF model and the V32 planar model have separate checkpoints and distinct evaluation roles.

## V31 contact events and spin

### Training design

[Two training runs](../shooting_lab/train.py) start from the [V29 contact network](../reference/adjoint/model/weights.npz). They use 192 four-body trajectories of 72 seconds and 24 validation worlds from [the V27 archive](../reference/coupled/training/). Each run takes 1,440 updates with the same sample order, initial parameters and optimizer schedule. Forty-eight continuous streams traverse the training set once. Forty-eight additional crops per update mix random starts and impacts. States carry across 12-step derivative truncations. The 60 Hz model receives supervision at 1, 3, 6 and 12 ticks and retains V29's angular impulse and energy penalties.

- **Full** weights windows without pair contact, those containing the first impact and those with a repeated impact by 0.65, 1.4 and 1.8. Six quiet 60 Hz bins separate distinct events. Weights are normalized separately for streams and crops. Reference events are training labels only.
- **Control** keeps the new architecture and sets all weights to one. Both runs select update 700 using the validation sum of position error in mm, geodesic error in degrees and angular speed error in rad/s. Full obtains 5.174 / 8.121 / 1.430. Control obtains 5.145 / 8.054 / 1.419. [Checkpoint replay](../shooting_lab/selection.py) checks both against 264 validation windows.
- **No spin** disables the new head at inference with all other Full weights frozen. The [22→24→16→3 MLP](../recursive_lab/model.py) takes contact features, impulse and relative angular rate. It outputs a bounded moment-arm correction and torsional term. The [integrator](../implicit_lab/engine.py) adds the angular impulse before updating attitude. Internal pairs receive opposite corrections. Unloaded contacts receive zero. A zero-initialized final layer recovers the starting law.
- **Equal mix** averages Full and V29 position and rotation predictions with a chordal rotation mean, support projection and overlap repair. This doubles prediction work and changes the readout. Each recurrence keeps its own state.

### Independent open loop

[Forecasts](../shooting_lab/predict.py) use initial conditions, geometry, an independent property probe and prescribed forcing. CPU PhysX TGS with continuous collision detection records labels at 120 Hz. Forecasts run open loop at 60 Hz and are scored at 10 Hz. Fresh seeds keep established held-out shapes. Every entry gives mean position error in mm and SO(3) rotation error in degrees over objects, frames and worlds.

| Test | V29 | Control | No spin | Full | Equal mix |
|---|---:|---:|---:|---:|---:|
| [48 × five bodies, 24 s](../reference/shooting/scores/s31five.json) | 72.11 / 79.96 | 69.65 / 80.30 | 75.43 / 83.29 | 74.22 / 80.66 | 69.01 / 78.38 |
| [16 × eight bodies, 84 s](../reference/shooting/scores/s31eight.json) | 88.25 / 99.45 | 94.41 / 94.92 | 93.66 / 101.23 | 93.32 / 94.60 | 83.00 / 94.26 |
| [16 × eight bodies, 84 s replication](../reference/shooting/scores/s31confirm.json) | 104.52 / 100.91 | 106.23 / 105.74 | 104.81 / 104.47 | 112.01 / 103.95 | 97.89 / 99.24 |

The first eight-body test suggested the spin head reduced mean angular error by 6.63° [0.20, 13.14]. After seeing that result we captured an independent cohort with seed 31408. We kept the checkpoints, control and readout frozen. The estimated gain shrank to **0.52° [−5.66, 6.95]**. Event weighting also hurt position on the five-body test by 4.57 mm relative to Control. Intervals are unadjusted 95% paired percentiles over 10,000 world resamples.

![Impact-conditioned error, averages and paired uncertainty](../reference/shooting/dynamics.png)

The [impact windows](../shooting_lab/score.py) cover the next second after the indicated scene-level impact. The threshold is 0.001 N·s with 12 quiet 120 Hz ticks. The first eight-body test gives Full angles of 71.58°, 82.77° and 90.86° after events 2, 8 and 12. Replication gives 79.68°, 96.01° and 99.31°. Rotation still drifts after repeated contact.

[96 short rollouts](../reference/shooting/scores/local.json) start two simulator ticks before impact 1 or 2 in each five-body scene. At 200 ms Full reduces mean angular velocity error from 1.785 to 1.742 rad/s relative to No spin, but the orientation error increases from 18.56° to 18.66°. Positive energy excess rises from 1.60 to 3.01 µJ per tick. A learned torque is not a guarantee of dissipation.

### Visual hypotheses and uncertainty

[RGB-D tracking](../shooting_lab/vision.py) uses three-frame bursts on eight fresh five-body worlds. The 5 Hz schedule accepts 915 of 952 resets and the 1 Hz subset accepts 178 of 184. If the burst is invalid the current forecast continues. Four hypotheses combine V29 and V31 with raw or motion-gated velocity and spin estimates. For each target object and scored time, the scale combines RMS disagreement, 10% of the motion since the last reset and a floor of 0.5 mm or 0.5° in quadrature.

[Calibration](../reference/shooting/scores/vision.json) uses the eight earlier V29 camera worlds. The 90th percentile of normalized error is computed separately by method, frequency, quantity and motion stratum with a pooled fallback. Neighboring times are correlated. The bounds describe marginal errors for individual samples and provide no simultaneous trajectory guarantee.

| After the second impact, next 1 s | 1 Hz mm / ° | 5 Hz mm / ° |
|---|---:|---:|
| Hold observation | 31.01 / 15.70 | 11.40 / 4.29 |
| V29 gated | 5.45 / 6.63 | 1.44 / 1.50 |
| V31 raw | 7.02 / 8.29 | 1.60 / 1.70 |
| V31 gated | 7.00 / 8.42 | 1.50 / 1.55 |
| Four-hypothesis mean | 6.10 / 7.42 | 1.44 / 1.57 |

V31 without resets gave 52.05 mm / 72.78° on these windows. Gated V31's nominal 90% bounds covered **86.2% of positions and 89.5% of rotations** across all 5 Hz samples. Higher observation frequency contributed more than the new spin head. The [interactive replay](../reference/shooting/replay.html) includes misses and a bound toggle.

## V32 online multiple shooting

### What runs in the loop

The [Franka launcher](../shooting_franka.py) runs each policy from the same reset in each layout. One shared identification push leaves at most two planned pushes. The controller reads settled RGB-D poses and the measured hand impulse, updates a 49-point grid of target mass and friction, then constructs five weighted hypotheses. It executes the first action of its winning queue and measures again. The 5 Hz visual experiment above is separate from these post-stroke observations.

**Joint** reruns the V30 GPU policy using the frozen V29 6-DOF model on the new layouts. **Cold, Warm, Pre and Full** use a separate [differentiable planar network](../shooting_lab/surrogate.py) that predicts settled XY and yaw from a complete stroke. One MLP estimates free target motion using the oriented tile footprint and paddle reach. A shared edge MLP corrects the target and two neighbors as a function of predicted approach and clearance. This approximation omits intra-stroke twists, roll and pitch. The controller's gradients are derivatives of the reduced transition. The implicit V31 solver is evaluated separately on recorded commands.

[Training](../shooting_lab/fit.py) uses 9,216 older simulated pushes and 288 validation pushes. The adapted network mixes in 128 historical V28 Franka strokes. The simulation-only control omits them. Both run 2,400 updates and select update 2,200 on validation. A separate set of 95 V30 post-probe decisions calibrates the adapted model's next-target XY radius. In mm, the base scale is the square root of the sum of 3², squared material spread, (0.06 × predicted travel)² and (0.20 × maximum predicted neighbor drift)². The normalized residual order statistic multiplies this by 2.496. A constant 90% radius from the same data is 16.16 mm. These estimates are empirical and can shift after action selection.

### Trajectory optimization

1. [Seed 16 queues](../shooting_lab/shoot.py) per observation. Warm shifts the previous continuation into one seed after the next RGB-D update, preserving relative motion in the observed target frame. Clear pending actions at each new trial. Remaining seeds include straight, short and lateral commands.
2. At the two-push horizon, optimize a free intermediate XY and yaw for every candidate and material hypothesis. Evaluate the two segments in parallel in a CUDA graph, up to 160 transitions per sweep. The same physical action is shared across all five hypotheses. Each of four sweeps updates the state, controls and continuity multipliers. One-push searches have no interior knot.
3. Compute discrete reverse-mode adjoints for target error, neighbor motion, worst predicted drift and augmented continuity terms. Pre and Full apply a four-coordinate block inverse to the scaled action gradients. Its diagonal uses running RMS sensitivity and the rank-one term uses the mean gradient. Sherman–Morrison avoids a dense solve. [Tests](../tests/test_shooting_solver.py) compare with a dense inverse, finite differences and independent sequential integration.
4. Reintegrate all 16 original and 16 optimized candidates from the measured start, carrying the actual predicted intermediate state. This removes free-knot inconsistency before ranking. The two-stage Full mean knot defect fell from 9.83 to 6.67 mm before reintegration. The original joint objective uses target error, neighbor assignment and a soft penalty on 80% CVaR above 20 mm. Full adds 0.35 times the calibrated radius. This changed one selected action in the primary 24 searches relative to reranking those same proposals without that term.

### Primary closed-loop experiment

[60 episodes](../reference/shooting/scores/robot.json) use 12 paired layouts, six per friction cohort (μ = 0.187 / 0.477, seeds 32062 / 32063). Each robot completed three strokes. All 720 expected RGB-D body poses were available. Success requires final target error ≤10 mm and each neighbor within 20 mm of its reset position at every push endpoint. Drift is the mean of the maximum endpoint displacements. The archive also records peak displacement during the 240 Hz simulation.

| Policy | Search median / p95 ms | ≤200 ms | Miss mm | Drift mm | Drift breaches | Success |
|---|---:|---:|---:|---:|---:|---:|
| Joint, V30 | 466.20 / 936.73 | 0/24 | 23.47 | 23.43 | 6/12 | 2/12 |
| Cold | 10.43 / 23.96 | 24/24 | 13.85 | 46.56 | 10/12 | 1/12 |
| Warm | 9.28 / 12.03 | 24/24 | 19.24 | 47.39 | 10/12 | 0/12 |
| Pre, warm + preconditioning | 10.36 / 22.89 | 24/24 | 11.97 | 47.61 | 10/12 | 1/12 |
| Full, Pre + radius penalty | 9.57 / 14.84 | 24/24 | 16.56 | 47.52 | 10/12 | 1/12 |

Full's two-stroke and one-stroke medians were 11.74 and 9.05 ms. All 12 eligible continuations used warm starts. Complete search timing includes property estimation, candidate generation, CUDA replay, synchronization, transfers, risk ranking and decision construction. It excludes the probe, image processing, physics stepping and actuation. Model loading took 9–11 ms. Session warmup took 1.43–1.47 s including both baselines and shooting graphs. Timings were measured in fixed order on a shared workstation. They do not establish a hard real-time guarantee. Both the transition model and optimization algorithm change relative to V30.

![Primary V32 Franka executions and latency](../reference/shooting/franka.png)

The [video](../reference/shooting/franka.mp4) shows the first low-friction Full layout. Its final target error was 16.23 mm and its neighbor drift reached 74.56 mm. Full's nominal 90% XY radius covered 20 of 24 next actions (83.3%). Material spread alone predicted 1.21 mm RMS while measured error was 8.68 mm RMS. Fast planning leaves substantial model mismatch.

### Which errors transfer to actual pushes?

[192 independent one-second paddle trials](../reference/shooting/scores/arm32test.json) use a separate identification probe. Target XY error drops from V29's 7.93 mm to V31's 7.64 mm. The 24 trials with pair contact show a reduction from 11.52 to 11.12 mm while target yaw error increases from 16.80° to 17.14°. Adaptation changes surrogate XY error from 8.775 to 8.784 mm. Adapted radii cover 82.81% at a mean 13.43 mm versus 92.19% for the constant 16.16 mm bound.

The [fixed-command replay](../reference/shooting/scores/shadow.json) uses the same measured pre-stroke poses, scanned layouts, posterior centers and 24 post-probe commands actually executed by Full. Endpoint labels come from PhysX. This isolates prediction error on Full's actions. The comparison cannot predict what would happen if the other models chose their own actions.

| Predictor | Target XY mm | Target yaw ° | Neighbor XY mm | Maximum drift error mm |
|---|---:|---:|---:|---:|
| V29 | 5.13 | 5.66 | 2.30 | 3.60 |
| V31 without spin | 5.57 | 5.80 | 2.49 | 4.07 |
| V31 | 5.49 | 5.80 | 2.54 | 4.05 |
| Planar simulation-only | 7.62 | 10.62 | 7.36 | 14.21 |
| Planar adapted | 7.28 | 11.70 | 7.45 | 14.29 |

### Independent follow-up on neighbor motion

After observing the primary drift regression, we froze the models and added a [more restrictive ranking rule](../shooting_lab/guard.py). Guard adds 2.4 times the positive part of tail displacement above 10 mm, plus 1.2 times the shortfall from 4 mm of clearance to the neighbors' reset footprints. It checks the central predicted endpoints against oriented tiles. It cannot guarantee continuous separation.

[36 new episodes](../reference/shooting/scores/followup.json) use seeds 32071 / 32072 with the same layout generator. All 432 expected body poses were recovered. Each method had 24 searches.

| Policy | Median / p95 ms | ≤200 ms | Miss mm | Drift mm | Drift breaches | Success |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 435.69 / 936.18 | 0/24 | 23.74 | 18.88 | 2/12 | 4/12 |
| Full | 9.81 / 18.72 | 24/24 | 13.83 | 33.48 | 8/12 | 2/12 |
| Guard | 9.75 / 21.50 | 24/24 | 29.62 | 17.92 | 4/12 | 0/12 |

Guard changed 18 of 24 immediate actions when reranking at the same observed states. Compared with Full on separately executed paired trials, it cut drift by 15.56 mm [6.71, 26.25] and increased target miss by 15.78 mm [5.69, 28.39]. Intervals use 5,000 paired layout resamples. This setting is too conservative for the task. The most useful next experiment is to train specifically on neighbor motion during the final stroke and screen a few finalists with a higher-fidelity contact model, charging that verification to the same 200 ms budget.

## Reproduction

Use Python 3.12 and [requirements-world.txt](../requirements-world.txt), with CUDA-enabled PyTorch for training, online control and full decision replay. The published run used PyTorch 2.11.0+cu128, the local Isaac Sim launcher and existing Panda assets. Full and reduced models have separate training commands. No SDK binaries, cached renders or robot assets are required for CPU scoring of the published archives.

The [audit](../shooting_lab/audit.py) checks 244 source fingerprints, checkpoint selection, accelerator calibration, archived poses, action proposals and scores. By default CPU replay checks the first 100 ms of each open-loop forecast, validates the recorded GPU proposals and rebuilds the ranking. Add `--full` for all open-loop frames and `--gpu` to recompute the GPU planner from pre-action observations. Timing summaries use the stored measurements. Different hardware and library versions can change contact choices. The long audit can take many minutes.

```powershell
python -m unittest discover -s tests
python -m shooting_lab.audit reference/shooting --full --gpu
python -m tools.shooting_dynamics reference/shooting
python -m tools.shooting_franka_figure reference/shooting
python -m tools.shooting_replay reference/shooting
```

### Fresh run

Keep the V27–V30 reference inputs in place for training, calibration and baselines. Choose a new destination. The main and follow-up cohorts have separate manifests.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/shooting-new'
python -m shooting_lab.train reference/coupled/training "$dest/model"
python -m shooting_lab.train reference/coupled/training "$dest/control" --control
python -m shooting_lab.fit "$dest/sim" --sim-only
python -m shooting_lab.fit "$dest/push"
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits s31five s31eight arm32test
& $kit -B -u "$PWD/object_generate.py" --out "$dest/confirm/data" --batch-size 16 --splits s31confirm
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --renders 6 --hz 5 --splits s31five
Copy-Item "$dest/camera/s31five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
python -m shooting_lab.predict "$dest" --device cpu
& $kit -B -u "$PWD/shooting_franka.py" --out "$dest/robot/low" --model "$dest/push/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/shooting_franka.py" --out "$dest/robot/high" --model "$dest/push/weights.npz" --split high --renders 6
& $kit -B -u "$PWD/shooting_check.py" --out "$dest/followup/low" --model "$dest/push/weights.npz" --split low --renders 6
& $kit -B -u "$PWD/shooting_check.py" --out "$dest/followup/high" --model "$dest/push/weights.npz" --split high --renders 6
python -m shooting_lab.report "$dest" --gpu
python -m shooting_lab.audit "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
```
