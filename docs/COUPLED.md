# V27–V28 | Implicit contact inside Franka MPC

[中文摘要](README.zh-CN.md) · [Solver](../coupled_lab/solver.py) · [Planner](../coupled_lab/planner.py) · [Scores](../reference/coupled/scores/) · [Franka video](../reference/coupled/franka.mp4) · [Download RGB-D replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/coupled/replay.html)

**A more accurate contact solve helped near impact. Long-range orientation remained difficult.** In 96 matched collision starts, the count above 1% relative residual fell from 45 with scalar Jacobi scaling to 7 with adaptive block Newton–PCG. The new checkpoint reduced the 200 ms rotation error from 18.83° to 18.34° against V25. It lost 9.59° on the 84 s open-loop comparison.

**The learned implicit model now selects real actions in simulated closed loop.** Joint planning completed all three strokes on all 12 layouts, compared with 11 early stops under the conservative V26 screen. It met both the placement and neighbor-motion criteria in two layouts, tying the older V26 risk policy. The median online decision took 6.84 s after probing.

![Numerical ablations and the effect of visual updates](../reference/coupled/summary.png)

## V27 numerical method

The [shared dynamics kernel](../implicit_lab/engine.py) integrates velocity, spatial angular momentum, translation and SO(3) orientation at 60 Hz. The [contact geometry](../recursive_lab/manifold.py) selects up to four floor corners per object and four tile pairs per object pair. The [V25 compliant Coulomb potential](IMPLICIT.md#differentiable-multipoint-solve) gives the stationarity equation `F(x) = x − Bᵀ j(x) = 0` for mass-normalized twist increments. The effective matrix is `H = I + Bᵀ diag(w DP) B`. The contact network adjusts friction, restitution, inverse compliance and the tangential bias. Geometric feature changes, wall clamping and rest heuristics are piecewise operations.

* [Block Jacobi](../coupled_lab/solver.py) extracts a 6 × 6 block of the symmetric Newton matrix per rigid body. It retains translation–rotation couplings within a body. Cholesky factors give inverse blocks for PCG, with a diagonal fallback for failed factorizations. Couplings across bodies remain in the full matrix-vector product.
* The relative residual is `ρ = ‖F‖ / max(‖F₀‖, 10⁻⁶)`. Each world freezes once `ρ ≤ 0.001` or after five Newton steps. For each live step, CG targets a relative residual of `clip(0.08 √ρ, 0.002, 0.08)` with at most six iterations. The lowest potential among fractions 1, 1/2, 1/4 and 0 decides the line search. All worlds share kernels. Masked iterations still consume compute.
* The backward pass uses the implicit function theorem at the approximate solution with the selected contact features held fixed. It solves a dense adjoint by Cholesky. [Numerical tests](../tests/test_coupled_solver.py) cover the solver and gradients. The gradient is approximate near a feature switch or a loose root.
* [Kinematic tool contact](../coupled_lab/paddle.py) adds four paddle–tile candidates per body to the **same** solve. The known paddle velocity enters relative point velocity, the paddle has no dynamical unknowns and its restitution is zero. Its support stiffness is fixed. The contact network was trained on free objects only. The arm rollout models a prescribed tool path with lift and settling, while Isaac Sim executes actual joint commands. The free-body box walls are disabled for arm predictions.

### Data and training

The [protocol](../object_lab/protocol.py) uses independent random seeds with the same held-out shape families as earlier releases. The simulator was Isaac Sim 6.2.0-rc.14 with CPU PhysX TGS, CCD and 120 Hz free-body capture. Each forecast gets the initial pose and twist, the force schedule, body outlines and a frozen V21 property code from an isolated one-second probe. Future state and pair impulses are scoring labels. The camera track replaces supplied outlines with an upright RGB-D scan. Arm inference uses a separate shared probe.

| Dataset | Worlds × objects | Duration | Seed |
|---|---:|---:|---:|
| i27train | 192 × 4 | 72 s | 27104 |
| i27val | 24 × 4 | 72 s | 27204 |
| i27five | 48 × 5 | 24 s | 27305 |
| i27eight | 16 × 8 | 84 s | 27308 |
| arm28test | 96 × 3 | 1 s | 28303 |
| i27confirm, follow-up | 16 × 8 | 84 s | 27408 |

[Training](../coupled_lab/train.py) used PyTorch 2.11.0+cu128 on an RTX 4090. Each of two runs used seed 27028 and 2,880 optimizer updates. Forty-eight continuous streams advance six 60 Hz ticks per update. The state crosses every 100 ms truncation boundary, while the gradients stop there. An additional 80 short windows per update include 40 impact-biased samples. The continuous-stream loss weight is 0.06. Each run covers all 192 sequences once.

The objective combines smoothed absolute errors in position, rotation matrix, velocity and spin. Both models have 2,516 trainable parameters and share initialization, batches, training duration, learning-rate schedule and selection procedure. The score sums 200 ms errors in mm, degrees and rad/s on 24 starts and 240 validation impact windows.

| Run | Loss coefficients | Selected update | mm | Degrees | rad/s |
|---|---|---:|---:|---:|---:|
| [Rotation emphasis](../reference/coupled/model/train.json) | 1, 2, 0.1, 0.012 | 288 | 5.293 | 8.266 | 1.435 |
| [Original weighting](../reference/coupled/control/train.json) | 1, 1, 0.1, 0.004 | 288 | 5.259 | 8.156 | 1.434 |

Later optimization failed to beat these early checkpoints. V28 uses the prespecified rotation-emphasis model. The matched control has the lower validation error. There is one seed per loss configuration.

## Ablations

### Matched impact systems and recursive prediction

[The local test](../reference/coupled/scores/local.json) samples two impacts from each five-body test world. An impulse over 0.001 N s starts an event after at least 12 quiet source ticks. For the single-system comparison we initialize at the measured state immediately before each impact transition. For the 200 ms comparison we start two 120 Hz ticks earlier and propagate without further observations. No measured restart enters the long open-loop evaluation.

| Method | Matched steps above 1% | Above 0.1% | CG per step over 200 ms | mm at 200 ms | Degrees at 200 ms |
|---|---:|---:|---:|---:|---:|
| Frozen V25, fixed 60 Hz | 41 | 76 | 15 | 10.99 | 18.83 |
| V27 scalar, 3 × 5 | 45 | 77 | 15 | 10.90 | 18.90 |
| V27 block, 3 × 5 | 30 | 65 | 15 | 10.92 | 18.63 |
| V27 adaptive block | 7 | 13 | 13.49 | 10.80 | 18.34 |
| V27 block, 7 × 10 | 0 | 1 | 70 | 10.76 | 18.52 |

The four V27 rows use identical weights. The matched impact step alone required 1,592 logical CG iterations under adaptation versus 1,440 at the fixed budget. Across full windows the adaptive count averaged 13.49 per step because quieter steps needed less work. The comparison with V25 includes a different training run and data. Iteration counts provide no wall-clock speed guarantee.

### Open loop

The [five-body](../reference/coupled/scores/i27five.json) and [eight-body](../reference/coupled/scores/i27eight.json) tests store 10 Hz poses from uninterrupted 60 Hz trajectories. Errors use centroid distance and sign-invariant quaternion geodesic angle. Impact 2 averages the following one-second window. The three-way mean uses the two training objectives plus the adaptive solver with contact corrections disabled. Positions are averaged and rotations use the dominant eigenvector of the quaternion second moment.

| Method | 24 s mm / ° | Impact 2 ° | 84 s mm / ° | Impact 2 ° |
|---|---:|---:|---:|---:|
| V25 fixed | 81.61 / 86.77 | 61.29 | 104.42 / 95.51 | 72.07 |
| V27 scalar | 76.26 / 87.40 | 64.67 | 103.54 / 106.32 | 76.99 |
| V27 fixed block | 72.18 / 86.74 | 61.03 | 94.65 / 105.11 | 74.89 |
| V27 adaptive block | 75.71 / 87.56 | 60.22 | 98.34 / 105.09 | 74.57 |
| Original loss weights | 75.32 / 87.23 | 62.74 | 96.98 / 103.75 | 72.25 |
| Contact network off | 76.46 / 83.68 | 61.10 | 96.05 / 103.09 | 71.66 |
| Three-way mean | 68.14 / 83.88 | 60.01 | 82.00 / 99.05 | 69.78 |

Over 84 s the adaptive model's rotation regression against V25 was 9.59° with a paired 95% bootstrap interval of 2.09° to 17.07° across 16 worlds. The raw three-way mean improved centroid error by 22.42 mm [12.31, 31.70]. This comes at a geometric cost. The share of sampled object pairs with overlap above 5 mm rose from 0.053% to 3.69%. Incompatible predicted poses can average into intersecting bodies. The mean is a diagnostic readout and is excluded from the controller. All open-loop intervals use 10,000 paired world resamples.

### Follow-up on a new seed

After observing the 84 s regression, we froze two alternative readouts and [collected another 16 eight-body worlds](../reference/coupled/confirm/data/manifest.json). Both mix the V25 fixed and V27 adaptive predictions. One gives them equal weights. The other uses V24's 24 s decay toward V25. Both project positions into the arena and apply tile separation without changing orientation. Readout corrections never feed back into either simulation.

| [Confirmation split](../reference/coupled/scores/i27confirm.json) | Mean mm | Mean ° | Impact 2 ° | Final six seconds ° |
|---|---:|---:|---:|---:|
| V25 fixed | 93.67 | 100.20 | 69.10 | 107.56 |
| V27 adaptive | 101.03 | 97.07 | 66.92 | 107.89 |
| Equal + separation | 88.70 | 96.80 | 65.80 | 106.83 |
| Decay + separation | 90.85 | 98.09 | 65.88 | 107.22 |

On this split the equal readout gained 4.96 mm [0.90, 9.02] and 3.40° [0.27, 6.82] over V25. It had two pair overlaps deeper than 5 mm among 37,632 sampled pairs. The gain for V27 alone changed sign across the two splits and its follow-up interval spans zero. The raw three-way mean in the primary study and the two-way corrected readouts here are different methods evaluated on different worlds.

## V28 visual feedback

The [camera evaluation](../coupled_lab/vision.py) uses the first eight i27five worlds. An RTX overhead view separates five colors and fits poses to scanned tile outlines. A burst contains RGB-D frames at offsets −3, −1 and 0 physics ticks. The update takes effect only after the forecast at the boundary. Invalid bursts extend the previous trajectory. Of 952 scheduled 5 Hz updates, 907 were accepted. Subsampling to 1 Hz accepted 177/184.

The spin estimator blends the longer rotation difference with the latest increment when translation or spin changes quickly, rejects unsupported jumps and suppresses jitter on resting surfaces. All methods share update times. V25 uses its original adaptive **time step** here. V27 and V28 use a fixed 60 Hz physical step with adaptive **solver tolerance**.

| [Method](../reference/coupled/scores/vision.json) | Run mean mm / ° | Impact 2 mm / ° |
|---|---:|---:|
| V27 open loop | 76.91 / 87.79 | 38.19 / 47.98 |
| V25 restart at 1 Hz | 7.16 / 8.25 | 9.31 / 10.29 |
| V27 restart at 1 Hz | 6.85 / 7.93 | 7.81 / 8.63 |
| V28 corrected at 1 Hz | 6.62 / 7.88 | 7.73 / 9.51 |
| V25 restart at 5 Hz | 2.31 / 2.41 | 1.45 / 1.67 |
| V27 restart at 5 Hz | 2.17 / 2.47 | 1.48 / 1.98 |
| V28 corrected at 5 Hz | 2.17 / 2.46 | 1.52 / 2.18 |

Frequent updates account for most of the improvement. The spin change slightly improves the V27 run mean but worsens both second-impact windows. V25 retains the lowest 5 Hz angular error. [Download and open the HTML replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/coupled/replay.html) to inspect individual impacts.

## Franka closed loop

![Executed pushes, forecast outlines, stops and 240 Hz neighbor motion](../reference/coupled/franka.png)

[One-stroke transfer](../reference/coupled/scores/arm28test.json) tests the tool predictor separately on 96 kinematically driven PhysX trials. Target translation and rotation errors were 6.24 mm / 9.81° for V21, 9.08 mm / 13.95° for V23 and 6.52 mm / 13.17° for V27. Only 12 trials had inter-object impulse over 0.001 N s. The V27 contact subset averaged 6.37 mm / 9.69°.

### What the online controller receives

In [12 paired layouts](../coupled_lab/robot.py) the target mass ranges from 132 to 318 g and the friction coefficients are 0.187 and 0.477. Seeds 28062 and 28063 are distinct from development. The initial push is the same V26 probe for all policies. After each stroke, RGB-D poses and one scalar hand impulse update a 49-point target material posterior. Neither future images nor ground-truth states are planning inputs. The camera spin experiment is separate. Franka starts each new trajectory from settled poses with zero initial twist.

The [new search](../coupled_lab/planner.py) reduces the posterior to five weighted mass/friction samples, clipped to the training domain. It batches up to 20 first actions, keeps up to four prefixes and proposes up to five continuations per prefix. Each physical action is identical across hypotheses. V27 advances all objects under that action. The controller executes only the first stroke, measures again and replans. Both **Target** and **Joint** use the same search and learned implicit solver. The action search is discrete and uses forward predictions without differentiating through the controller.

* **Target** minimizes posterior mean terminal distance to the target goal.
* **Joint** chooses a desired outward shift of 0, 10 or 18 mm for each neighbor and the target stroke sequence together. The added cost per neighbor is 0.36 times expected assignment error, 0.10 times desired motion and 0.52 times any clearance shortfall below 2 mm at the goal. Clearance uses predicted central target orientation and initial neighbor orientations. Neighbor motion results from contact during a push.
* Let D be the maximum displacement of either neighbor from reset at any predicted push endpoint. The constraint is `CVaR₀.₈(D) ≤ 20 mm + ξ` with nonnegative slack ξ. Joint minimizes the combined cost plus 1.20 times the minimum slack. The worst 20% is integrated with fractional mass at the tail boundary. This permits budget overruns.
* **Risk** and **Guard** retain the earlier V26 graph-based policy and its conservative geometric screen. Their action set, material quadrature and transition model differ from the two new policies.

### Measured results

Each layout receives at most three pushes by the simulated joint-driven Panda. Peak displacement is measured over 240 Hz samples. Success requires final error at most 10 mm and displacement at most 20 mm at every push endpoint. The peak and endpoint breach counts agree here. Timings are median wall seconds per decision after the probe, excluding camera capture and execution. Simulations and CPU scoring ran concurrently on a shared machine.

| [Policy](../reference/coupled/scores/robot.json) | Goal mm | Mean peak mm | Within 10 mm | Breaches | Early stops | Both met | Plan s |
|---|---:|---:|---:|---:|---:|---:|---:|
| V26 Risk | 12.01 | 38.94 | 4/12 | 9/12 | 0/12 | 2/12 | 0.97 |
| V26 Guard | 78.84 | 1.30 | 0/12 | 0/12 | 11/12 | 0/12 | 0.93 |
| V28 Target | 6.04 | 45.47 | 11/12 | 11/12 | 0/12 | 1/12 | 6.76 |
| V28 Joint | 18.08 | 31.98 | 4/12 | 9/12 | 0/12 | 2/12 | 6.84 |

All 528 expected poses were recovered. Joint used 3,600 hypothetical single-stroke rollouts across 24 post-probe decisions. It assigned a nonzero neighbor shift in 19 decisions, used positive slack in 16, and changed the first action versus Target in 20. Compared with Target, Joint reduced maximum **endpoint** drift by 13.49 mm [6.62, 21.89] but increased goal error by 12.04 mm [4.08, 21.12]. The endpoint drift reduction versus V26 Risk was 6.96 mm [−1.59, 17.80]. Intervals use 5,000 paired bootstrap samples of layouts.

The [same-observation ablation](../reference/coupled/scores/decisions.json) removes either assignment costs or the tail penalty from the logged joint search. Removing assignment costs changes 9/24 immediate actions. Removing the tail penalty changes 15/24. These are counterfactual decisions without new executions. The successful Joint layouts were L05 and H05. The [video](../reference/coupled/franka.mp4) shows the first low-friction layout L00, which missed the target and moved the neighbor too far. The present controller is suited to stepwise simulated trials. Its planning latency and frequent budget overruns remain open issues.

## Reproduction

Use Python 3.12 and [requirements-world.txt](../requirements-world.txt) for the analysis commands and the separate Isaac Sim launcher for scene capture. The CPU audit validates 146 [source hashes](../reference/coupled/sources.json), verifies training and checkpoint selection, replays the first 100 ms of each archived forecast and recomputes all eight scores. It reconstructs the robot decisions from RGB-D and hand impulse logs. Stored wall times are checked for validity and summarized. To regenerate every long-horizon forecast on matching hardware add `--full`. CPU kernels, library versions and feature ties can change long rollouts.

```powershell
python -m unittest discover -s tests
python -m coupled_lab.audit reference/coupled
python tools/coupled_summary.py reference/coupled
python tools/coupled_franka_figure.py reference/coupled
python tools/coupled_replay.py reference/coupled
```

### New runs

Use a new directory. For exact training inputs, skip the training capture and packing steps and substitute `reference/coupled/training` for the source of each training command. [The published shards](../reference/coupled/training/) contain 60 Hz states, averaged commands, contact flags and frozen probe features. Raw training captures, Kit caches, intermediate renders and robot assets stay local. Reference hashes apply only to the archived run.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/coupled-new'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/raw" --batch-size 48 --splits i27val i27train
python -m recursive_lab.pack "$dest/raw" "$dest/training" --keys i27train i27val
python -m coupled_lab.train "$dest/training" "$dest/model" --steps 2880
python -m coupled_lab.train "$dest/training" "$dest/control" --steps 2880 --control
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits i27five i27eight arm28test
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --renders 6 --hz 5 --splits i27five
Copy-Item "$dest/camera/i27five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
python -m coupled_lab.predict "$dest" --device cpu
& $kit -B -u "$PWD/object_generate.py" --out "$dest/confirm/data" --batch-size 16 --splits i27confirm
python -m coupled_lab.predict "$dest" --device cpu --keys i27confirm --methods v25 adaptive
& $kit -B -u "$PWD/coupled_franka.py" --out "$dest/robot/low" --model "$dest/model/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/coupled_franka.py" --out "$dest/robot/high" --model "$dest/model/weights.npz" --split high --renders 6
python -m coupled_lab.score "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
```
