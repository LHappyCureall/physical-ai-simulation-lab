# V19–V20 · Physics-constrained object dynamics and online Franka planning

[Code](../constrained_lab/) · [Weights](../reference/constrained/model/) · [Matched training control](../reference/constrained/control/) · [All scores](../reference/constrained/scores/) · [Franka video](../reference/constrained/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/constrained/replay.html) · [中文](README.zh-CN.md)

**Can a solver enforce geometry while the network predicts what happens next?** The solver eliminated predicted table crossings deeper than 5 mm in the free-body tests. It did not recover the correct rotations after repeated impacts. On the new five-body split the constrained predictor actually lost 4.39 mm of mean position accuracy against the prior checkpoint. The most useful rotational information came from recent RGB-D frames.

On the robot, updating a physical belief and checking the last queued action yielded 7.62 mm mean endpoint error versus 9.67 mm when rerunning the V18 risk controller. The paired interval spans zero. This study concerns a simulated Panda and a limited family of rigid compounds.

## Experiments and independence

All new source trajectories came from Isaac Sim 6.2.0-rc.14 with CPU PhysX at 120 Hz. Training and RTX rendering ran on a local GeForce RTX 4090. The reference checkpoint was [V17–V18](OBJECT.md). We kept its 58 training shapes, five development shapes and eight held-out shapes, defined up to reflection and quarter turns. All V19 motion and V20 robot trials have new seeds. They test new interactions with the previously held-out family. No new mesh distribution is implied.

| Data | Worlds or paired trials | Duration or budget | Role |
| --- | ---: | --- | --- |
| Four-body training | 384 | 24 s | New long sequences |
| Kinematic paddle training | 9,216 | 1 s probe + 1 s action | Reused V18 examples |
| Development | 48 four-body worlds, 288 paddle actions, 3 robot layouts | 24 s, 1 s, 3 pushes | Validation and integration |
| Five bodies | 72 | 12 s | Test with camera subset on first eight worlds |
| Eight bodies | 24 | 36 s | Test beyond training horizon |
| Kinematic paddle | 384 | 1 s probe + 1 s action | Independent endpoint and uncertainty test |
| Articulated Franka | 12 layouts × 4 policies | Three pushes including the probe | Two friction cohorts |
| Six-body follow-up | 32 | 18 s | Fresh check of a later geometric repair |

Free-body experiments assume a known rigid starting state and future applied impulses. A separate one-second calibration pulse provides simulator-measured X displacements and a known external impulse per object. Geometry descriptors come from the footprints, or from the initial calibrated scan in the RGB-D subset. No future contacts, masses or friction labels from the test query are given to the predictors. The robot instead observes segmented RGB-D poses and an aggregate hand impulse for each completed push. Colored surfaces distinguish instances. Tile size, camera calibration and an upright separated shape scan are assumed.

[Split definitions](../object_lab/protocol.py) · [Robot layouts](../constrained_lab/robot.py) · [Input hashes](../reference/constrained/sources.json) · [Test data](../reference/constrained/data/)

## V19 · Contact as a differentiable layer

A 72-unit GRU processes each object separately. A graph with learned contact gates mixes messages at each prediction horizon. The warm start preserves the V18 probe encoders and probe response network. They stay frozen. The recurrent, graph and output layers continue learning. A new readout emits a central SE(3) prediction, two alternative pose offsets, planar RMS error and a positive contact stiffness factor. Each relative rotation is a world-frame exponential map composed with the initial orientation.

For each of the three hypotheses, let $p$ be predicted centers, $M$ diagonal masses estimated from probes and $J$ the signed contact directions at fixed predicted orientations. We minimize a mass-weighted positional penalty

$$
E(x)=\tfrac12(x-p)^\top M(x-p)+\tfrac12\sum_a k_a [b_a-J_a x]_+^2.
$$

Table and wall terms use the support of every oriented box tile. Inter-object contacts use radius 19 mm center spheres with normals frozen at $p$. The learned per-object multiplier is bounded between 0.5 and 1.5. We refresh the active constraints $A$ twice. The semismooth Newton system uses a matrix-free product

$$
H v=M v+J_A^\top \big(k_A\odot J_A v\big),\qquad H\Delta x=-\nabla E.
$$

Each step takes three Jacobi-preconditioned conjugate-gradient iterations. The diagonal includes mass and active constraint contributions. Positive masses make each fixed-active-set system SPD. Final componentwise projection enforces oriented table support and arena walls, with walls disabled for paddle and robot motion. The exact guarantee on table clearance comes from this final projection. The solver updates positions at fixed orientations. PhysX generates the training targets and executes robot contacts separately. No gradients pass through PhysX. The learned layer does not solve angular impulse balance or a Coulomb friction complementarity system.

We batch independent worlds, horizons and hypotheses in PyTorch, unroll the contact iterations for backpropagation, and use the same vectorized solver in NumPy inside Isaac Sim. No global dense Hessian is assembled in the production solve. The diagnostics form small dense matrices only to inspect eigenvalues. The parallelism is within a single GPU and batched CPU simulation.

[Contact kernel](../constrained_lab/contact.py) · [Training loop](../constrained_lab/train.py) · [Portable inference](../constrained_lab/model.py) · [Numerical audit](../constrained_lab/numerics.py)

### Matched continuations

Both runs used seed 19020 and 12,000 AdamW updates, each combining 12 free trajectories with 48 paddle trajectories. The free GRU unrolls 240 prediction bins. Half start at the beginning, half restart at random measured states. Loss samples the first three and 12 random in-range horizons. Padded controls after a restart carry no supervision. Paddle loss samples two interior horizons and the endpoint. The central hypothesis is supervised directly, with additional best-of-three and mean penalties. Loss also includes pose error before correction, correction size in the constrained run, contact classification and a planar error scale. The control omits the solve and its correction cost. The model has 64,045 parameters including frozen layers.

We select each checkpoint by validation centroid mm + 0.8 × SO(3) degrees + 4 × paddle endpoint mm. Both selected step 3,600 independently. The validation procedure then fits an RMS gain per stream. [Joint training trace](../reference/constrained/model/train.json) · [Control trace](../reference/constrained/control/train.json)

### Preconditioning and contact accuracy

![Krylov residuals and body-pair overlap counts](../reference/constrained/numerics.png)

From 1,920 primary-branch frames in the first 16 five-body worlds we retained 162 systems with an active body pair and a second-step right-hand side norm above 0.00001 kg m. For each, both CG variants received the same frozen Hessian and right-hand side. The median condition number changed from **25.29 to 12.28** after symmetric diagonal scaling. At three iterations the median relative residual fell from **0.0640 to 0.0335**. PCG had a smaller residual in 127 of 162 systems. This measures linear convergence at a fixed budget. The no-Jacobi ablation below shows essentially unchanged pose scores. [Residuals for 1, 2, 3, 5 and 8 iterations](../reference/constrained/scores/numerics.json)

| Predictor | 5 bodies, 12 s | 8 bodies, 36 s | Paddle endpoint |
| --- | ---: | ---: | ---: |
| V18 checkpoint | 75.72 | 95.87 | 7.25 |
| Continuation without contact | 76.01 | 90.51 | 7.37 |
| Same control with solver at inference | 79.37 | 94.38 | 7.39 |
| Joint model with solver disabled at inference | 77.08 | 91.71 | 7.29 |
| Joint model without pair terms | 80.10 | 95.37 | 7.29 |
| Joint model without Jacobi | 80.12 | 95.38 | 7.29 |
| Joint model with probe code zeroed | 106.73 | 121.66 | 7.54 |
| Joint model with contact | 80.12 | 95.38 | 7.29 |

All values are millimetres. Free-motion scores average Euclidean centroid error over bodies and 10 Hz prediction times. The paddle column is target endpoint error. The joint predictor's paired gain over V18 was −4.39 mm on five bodies (95% interval −6.62 to −2.11), and +0.49 mm on eight (−3.72 to +4.98). The joint predictor also trailed the control with inference-only contact by 0.75 and 1.00 mm on these free-motion tests. This experiment supports enforcing feasibility, with no consistent gain in raw trajectory accuracy from training through contact.

For eight bodies the network estimated 112.47 mm planar RMS and measured 113.57 mm. On paddle actions the figures were 8.60 and 9.63 mm. A retrospective choice of the best of the three hypotheses for each complete eight-body world reduced 95.38 mm to 94.65 mm. For paddle endpoints the analogous oracle reached 7.00 mm. The oracle uses future labels only as a diversity diagnostic. The deployed controller weights its three branch costs 0.70, 0.15 and 0.15 and propagates the central branch between actions.

[Five-body scores](../reference/constrained/scores/c19five.json) · [Eight-body scores](../reference/constrained/scores/c19eight.json) · [Paddle scores](../reference/constrained/scores/arm20test.json)

### Where penetration remained

For the eight-body test, table penetration deeper than 5 mm affected 96.15% of V18 predictions, 90.23% of the raw joint model predictions and 0% after solving and projecting. Center spheres miss contacts between extended parts of irregular objects. The main scorecards sample exact tile overlap once per second. We added a separate follow-up checking **every 10 Hz frame** and correcting only horizontal position.

The [geometric pass](../constrained_lab/separate.py) checks the 15 separating directions of oriented box pairs. It finds horizontal translations that leave the union of forbidden intervals and shares the displacement by inverse estimated mass subject to available wall clearance. Up to five sweeps handle simultaneous overlaps. One body pair at one time counts once if any tile pair overlaps by more than 5 mm. This criterion does not measure the full translation required to separate a nonconvex union.

| Test | Pair-frames | Before | After | Mean XYZ before → after |
| --- | ---: | ---: | ---: | ---: |
| 5 bodies | 86,400 | 2,530 | 0 | 80.12 → 80.36 mm |
| 8 bodies | 241,920 | 7,622 | 4 | 95.38 → 95.55 mm |
| 6 bodies, fresh check | 86,400 | 2,452 | 0 | 88.02 → 88.20 mm |

The five- and eight-body results motivated this follow-up. The six-body check used new seeds held out from repair development. Four eight-body pair-frames still exceeded 5 mm, peaking at 6.65 mm. This is a postprocessing experiment outside the trained solver, the camera replay and the robot controller. The pass preserves height and rotation but can introduce discontinuities. [All-frame audit](../reference/constrained/scores/repair.json) · [Fresh check](../reference/constrained/check/)

## Continuous impacts and rotation

The first eight five-body worlds share scanned geometry. A three-frame burst is available at each update. The camera accepted 451 of 472 scheduled 5 Hz updates. A forecast at the current boundary is scored before any correction takes effect. A rejection extends the current forecast. The repeat window starts at the 100 ms bin of a subsequent scene impact above 0.001 N s after at least 12 clear physics ticks and lasts 1 s.

| Method on the same eight sequences | Mean XYZ | Mean angle | Repeat XYZ | Repeat angle |
| --- | ---: | ---: | ---: | ---: |
| V18 open loop | 80.82 mm | 84.13° | 60.23 mm | 73.61° |
| V19 open loop | 81.63 mm | 85.25° | 65.52 mm | 76.58° |
| Hold most recent pose at 5 Hz | 14.07 mm | 5.18° | 12.51 mm | 5.27° |
| V18 inertial feedback, 5 Hz | 7.38 mm | 3.82° | 7.07 mm | 4.19° |
| V19 raw reset, 5 Hz | 6.76 mm | 4.69° | 6.10 mm | 5.06° |
| V19 inertial feedback, 5 Hz | 6.82 mm | 3.85° | 6.12 mm | 4.19° |
| V19 support and confidence feedback, 1 Hz | 15.23 mm | 13.22° | 18.47 mm | 18.27° |
| V19 support and confidence feedback, 5 Hz | 6.77 mm | 3.78° | 6.11 mm | 4.28° |

The [feedback rule](../constrained_lab/vision.py) estimates time to support from measured spin and ballistic motion, damps rotation near the table and blends with the network using predicted contact and error scale. It uses heuristic damping and a short extrapolation window. The new rule had the lowest overall angle here, while V18's inertial feedback retained a small advantage in the repeat window. The full 36 s eight-body open-loop angle averaged **90.80°**. Reliable open-loop rotation remains unsolved.

[RGB-D scores](../reference/constrained/scores/vision.json) · [Download and open the offline viewer](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/constrained/replay.html)

## V20 · Sequential probes and guarded planning

[![Four matched policies on two friction cohorts](../reference/constrained/franka.png)](../reference/constrained/franka.mp4)

The new controllers maintain weights over 49 mass and friction combinations. Each completed stroke contributes displacement, yaw and a single hand-impulse measurement. A robust pseudo-likelihood combines the learned measurement model with the inverse probe encoder. Both use the same response, so the weights are approximate beliefs. Longer or more lateral actions and weak contact are downweighted. We retain the weighted response code and replace its first two coordinates with the posterior means.

The active policy scores 108 short strokes. Its information proxy is half the log determinant of identity plus the covariance of predicted, noise-normalized measurements under the current belief. The score also accounts for progress, predicted position error and neighboring motion. Every policy spends one of three pushes on the initial probe. A beam of four predicts the remaining pushes and replans after observation.

The guard re-evaluates the queued final command using the current RGB-D observation. It can keep the incumbent if the nominal improvement is small relative to predicted uncertainty, the largest branch regret is at most 6 mm and the start is still reachable. This is a planning heuristic. It makes no safety guarantee. [Policy implementation](../constrained_lab/planner.py)

### Paired results

We reran the frozen V18 risk controller as Legacy. Fixed, Active and Guard use the new model and sequential update. Fixed starts with a centered push. Active and Guard use the same probe rule and matched on the first action in all 12 layouts. Each policy executed 36 strokes. All 576 object poses at the decision frames were observed. The two friction cohorts use different layouts, so differences between cohorts cannot be attributed to friction alone.

| Controller | Mean final XY | Within 10 mm | Low friction | High friction | Mass MAE after pushes 1 → 2 | Friction MAE after pushes 1 → 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy | 9.67 mm | 7/12 | 9.77 | 9.57 | 39.5 → 39.5 g | 0.113 → 0.113 |
| Fixed | 8.74 mm | 8/12 | 6.60 | 10.89 | 39.9 → 41.1 g | 0.128 → 0.123 |
| Active | 7.77 mm | 9/12 | 7.09 | 8.46 | 42.4 → 44.1 g | 0.113 → 0.109 |
| Guard | 7.62 mm | 9/12 | 5.56 | 9.68 | 42.6 → 44.4 g | 0.114 → 0.110 |

Target masses span 127–323 g with object coefficients 0.137 and 0.507. The table coefficient is 0.32. The new estimators slightly improved friction error on the second update and worsened mass error. More observations did not guarantee better estimates.

Guard retained the queued action in 5 of 12 trials. Its mean gain over Legacy was 2.05 mm (paired bootstrap 95% interval −0.19 to +4.50). It won six layouts and lost six. No loss versus Legacy exceeded 5 mm. Against Active the mean gain was just 0.15 mm (−1.69 to +2.12). On H05, Guard ended 18.20 mm from the goal versus 12.19 mm for Active. The guard did not retain the incumbent in this trial. These are separate physical executions, and small differences in contacts or observations can alter beam selection. The policy comparisons do not isolate the effect of a single changed command.

[Detailed comparisons](../reference/constrained/scores/robot.json) · [Low-friction recordings](../reference/constrained/robot/low/) · [High-friction recordings](../reference/constrained/robot/high/) · [First Guard trial on L00](../reference/constrained/franka.mp4)

## Reproduction

Run from the repository root with NumPy, SciPy and Matplotlib. PyTorch is needed for training and gradient tests. The recorded training environment used PyTorch 2.11.0+cu128. The audit checks both selected checkpoints, frozen encoder parameters, input hashes, test inputs, poses, contact records, camera updates, solver diagnostics, uncertainty, pair overlaps and all 48 pixel-to-command robot replays. The reference data include packed 10 Hz training sequences, 120 Hz test recordings and the original capture manifests. The full-rate training trajectories stay local.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m unittest discover -s tests -p "test_constrained*.py"
python -m constrained_lab.audit reference/constrained
python tools/constrained_numerics.py reference/constrained
python tools/constrained_figure.py reference/constrained
python tools/constrained_replay.py reference/constrained
```

For a fresh run, set `ISAAC_SIM_ROOT` to the Isaac Sim installation. Use new output paths. The scoring script and controller use the original V18 baseline in `reference/objects/model` for comparison. The SDK launchers use new directories and write a completion marker. Re-rendering and fresh optimization may change results.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/constrained-new'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/dev" --batch-size 48 --splits c19val c19train
python -m object_lab.model "$dest/dev" "$dest/training" c19val c19train
python -m constrained_lab.train "$dest/training" reference/objects "$dest/model" --steps 12000
python -m constrained_lab.train "$dest/training" reference/objects "$dest/control" --steps 12000 --no-contact
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits c19five c19eight arm20test
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --splits c19five --renders 6 --hz 5
Copy-Item "$dest/camera/atlas.json","$dest/camera/c19five_camera.npz" -Destination "$dest/data"
& $kit -B -u "$PWD/constrained_franka.py" --out "$dest/dev-arm" --model "$dest/model/weights.npz" --split dev --renders 6
& $kit -B -u "$PWD/constrained_franka.py" --out "$dest/robot/low" --model "$dest/model/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/constrained_franka.py" --out "$dest/robot/high" --model "$dest/model/weights.npz" --split high --renders 6
python -m constrained_lab.score "$dest"
& $kit -B -u "$PWD/object_generate.py" --out "$dest/check" --batch-size 48 --splits c19check
python -m constrained_lab.followup "$dest"
python tools/constrained_figure.py "$dest"
python tools/constrained_numerics.py "$dest"
python tools/constrained_replay.py "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags +faststart "$dest/franka.mp4"
```

The next unresolved question is whether coupling angular impulse, friction and support with the recurrent state can preserve rotation between observations. Evaluate that change on new layouts before attributing a planning improvement to the solver.
