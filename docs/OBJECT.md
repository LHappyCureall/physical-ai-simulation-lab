# Object-Centric Unified Physical World Model

[Protocol](OBJECT_PROTOCOL.md) · [Training history](../reference/objects/model/train.json) · [Scores](../reference/objects/scores/) · [Franka video](../reference/objects/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/objects/replay.html)

**What can one probe tell a robot about the next collision?** A one-second controlled impulse helped predict where unfamiliar bodies would go. It provided very little protection against rotational drift. With five bodies and frequent camera observations, adding a short angular-velocity extrapolation improved rotation even over holding the most recent measured pose. The physical pushing experiment below tests how much transfers to a robot with a different contact mechanism.

## One network, two kinds of interaction

An object is represented by its initial rigid state, footprint support and moment features, an action description and an eight-dimensional code inferred from a previous probe. Two components of this code receive auxiliary mass and friction supervision. The other six are learned through the dynamics loss. A zero code serves as the prior. Training hides the probe from 20% of sampled worlds. Simulation properties supervise the encoders and the forward probe response model during training. They are withheld during planning and prediction.

A shared 72-unit GRU processes each object's controls at 10 Hz. At each horizon, provisional positions and hidden features produce directed edges between distinct objects. Learned contact gates weight incoming messages. Their sum changes the pose and uncertainty readouts. Contact labels come from measured pair impulses during training. The graph corrects each horizon's readout, with no feedback from the ground-truth contact sequence. The recurrent state itself evolves locally. Inputs do not depend on object index. Diagonal edges and padded nodes are masked. Tests permute the objects and check GPU training architecture against portable NumPy inference.

The network outputs metric translation and a world-frame rotation vector composed with the starting rotation. Error is geodesic on SO(3). An additional head estimates planar RMS error with a heteroscedastic loss and detached position residuals. Validation multiplies the predicted scale by 1.203 for free motion and 1.566 for paddle endpoints. This is an estimate of radial prediction error, with no guarantee of nominal confidence coverage.

[Source](../object_lab/) · [Checkpoint](../reference/objects/model/weights.npz) · [Training inputs](../reference/objects/training/) · [Physics recordings](../reference/objects/data/)

## V17 · How far does a probe generalize?

We used Isaac Sim 6.2.0-rc.14 with 120 Hz CPU PhysX and an RTX 4090 for training and rendering. The joint model has 63,408 parameters. Training ran for 36,000 optimizer updates with 24 motion windows and 96 paddle examples per update. Validation selected update 19,800. All tests below use that checkpoint. Long-horizon training includes full 12 s sequences. The 24 s test doubles the training horizon.

At test time each free body gets a separated calibration lane. Its known impulse and seven measured X displacements encode its properties. The query then starts from a new rigid state. These measurements come from the simulator. The free-body tests assume supplied initial states, prescribed future external forces and known geometry descriptors. The camera subset obtains geometry from a scan. No visual or contact observations from the future query enter open-loop inference.

| Population | Mean XYZ, full | Zero probe | Shuffled probes | Messages off | Initial pose hold | Full rotation | Full final XYZ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [96 × 3 bodies, 12 s](../reference/objects/scores/test3.json) | 78.48 mm | 107.95 | 126.92 | 83.08 | 241.98 | 86.88° | 88.46 mm |
| [96 × 5 bodies, 12 s](../reference/objects/scores/test5.json) | 81.64 mm | 103.56 | 122.34 | 82.39 | 228.94 | 82.88° | 97.99 mm |
| [16 × 8 bodies, 24 s](../reference/objects/scores/long8.json) | 92.83 mm | 114.48 | 138.69 | 95.36 | 223.62 | 84.77° | 119.45 mm |

XYZ denotes mean Euclidean centroid error in millimetres, pooled over bodies and times. Ablations alter the same frozen model at inference. Removing messages increased mean error by 4.61 mm on triples, with a paired 95% bootstrap interval of 3.21 to 6.09 mm. The intervals span zero on five and eight bodies. The probe gain on eight bodies was 21.65 mm, with an interval of 13.16 to 29.82 mm across 16 worlds. Rotation on that split barely changed from 84.89° with a zero code to 84.77° with the probe.

| Population | Mass MAE | Friction MAE | Contact AP / positive fraction | Predicted / observed XY RMS | Within 2 × predicted RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 bodies | 4.09 g | 0.0153 | 0.357 / 0.038 | 90.02 / 100.89 mm | 94.4% |
| 5 bodies | 5.07 g | 0.0187 | 0.271 / 0.051 | 87.12 / 104.60 mm | 92.0% |
| 8 bodies | 4.26 g | 0.0164 | 0.231 / 0.039 | 97.97 / 117.89 mm | 91.2% |
| [288 paddle targets](../reference/objects/scores/armtest.json) | 27.23 g | 0.0863 | 0.385 / 0.011 | 8.67 / 9.46 mm | 94.4% |

The error head distinguishes easier and harder pushes. On held-out paddle actions, observed RMS grew from 4.85 to 14.22 mm from lowest to highest predicted quartile. Longer open-loop forecasts are overconfident. The paddle target's mean endpoint distance was 7.34 mm with the code, 7.37 mm with a zero code and 8.16 mm with mismatched codes. Inferring a mass more accurately need not improve the action outcome.

### Physical feasibility check

The raw eight-body model put 93.8% of predicted body poses more than 5 mm through the table. Large orientation errors change the lowest point even at a plausible center height. We therefore added a **post hoc** check that translates each oriented compound back inside the arena while preserving rotation. This eliminated table crossings over 5 mm, but raised mean XYZ error to 96.45 mm. It does not resolve object-object overlap or restore correct contact timing. The reported open-loop results above are raw. They are unsuitable for collision-free control without further constraints. [Projection and paired world bootstrap](../reference/objects/scores/diagnostics.json)

### RGB-D feedback on eight five-body worlds

These are the first eight **five-body** trials. A canonical overhead scan recovers silhouettes on a known tile grid. Paint separates instances. Three-frame bursts provide pose and velocity. Measurements affect only subsequent forecasts. Occlusion and geometric consistency checks accepted 437 of 472 updates at 5 Hz. Of 7,080 object observations, 6,979 were finite and 6,968 met both the 3 mm and 5° tolerances.

| Prediction | Mean XYZ | Mean rotation | XYZ around second impact | Rotation around second impact |
| --- | ---: | ---: | ---: | ---: |
| Open loop | 72.56 mm | 80.07° | 66.03 mm | 80.55° |
| Measured reset at 1 Hz | 13.42 mm | 11.93° | 11.82 mm | 11.02° |
| Hold last pose at 5 Hz | 16.77 mm | 4.78° | 9.15 mm | 4.38° |
| Measured reset at 5 Hz | 7.98 mm | 4.97° | 6.45 mm | 4.60° |
| 5 Hz plus spin extrapolation | 7.98 mm | 3.95° | 6.45 mm | 3.40° |

At 5 Hz a plain learned reset lost to pose hold on angle. The final row replaces the first two rotation predictions after each accepted observation with a damped extrapolation of measured angular velocity. A predicted time to the support surface limits the extrapolation. The hybrid improved average angle over pose hold in all eight worlds. The improvement includes the measurement and analytic prior. [Camera results](../reference/objects/scores/vision.json)

## V18 · What changes when Franka chooses its first push?

[![Matched robot actions and endpoint errors](../reference/objects/franka.png)](../reference/objects/franka.mp4)

The model learns from kinematic strokes and transfers to a simulated, joint-driven Panda. The first observation provides a scanned shape and a pose. The active controller evaluates 90 short strokes under a 3 × 3 grid of hypothetical masses and coefficients. Its score rewards dispersion in predicted displacement, rotation and hand impulse while charging for missed progress and neighboring motion. This is a proxy for informativeness. A first push counts against the three-stroke budget. The first response supplies a persistent code. After each stroke a fresh RGB-D observation seeds a beam search over the remaining actions. The risk variant also penalizes the predicted planar RMS. The planner receives a single summed hand impulse per completed action. Simulator object poses, individual impulses and material labels are used for auditing.

Twelve held-out layouts, each with three unfamiliar footprints, were replayed under all four policies. Each trial has three pushes. The four policies share initial poses, assigned properties and goal within each layout. The target mass varies from 124 to 326 g. The target coefficient is fixed at 0.427 across these robot tests. The free and paddle tests provide the evidence about varying friction. All 576 decision-frame object poses were recovered. The 48 executions include 144 strokes.

| Policy | First move and subsequent use | Mass MAE | Friction MAE | Final XY miss | Within 10 mm | Predicted / observed stroke RMS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Blind | Centered probe, keep prior | 55.1 g | 0.107 | 8.47 mm | 9/12 | 8.16 / 7.55 mm |
| Fixed | Same centered probe, use code | 22.9 g | 0.066 | 8.71 mm | 8/12 | 7.81 / 7.12 mm |
| Active | Choose probe, use code | 27.9 g | 0.085 | 8.71 mm | 8/12 | 7.20 / 7.07 mm |
| Risk-aware | Active probe, then penalize predicted RMS | 27.3 g | 0.084 | 8.95 mm | 9/12 | 6.50 / 8.15 mm |

Blind still sees RGB-D after each push. The fixed controller more than halved the prior mass error. No tested strategy established a lower mean endpoint error than blind. The matched 95% bootstrap interval for blind minus active was −3.53 to +3.88 mm. All mass estimates are taken at the second decision. Active and risk use the same selection rule on the first move. Their separately captured observations led to matching first commands on 11 of 12 layouts, with layout 01 the exception. Blind and fixed matched on all 12. [Per-layout comparisons and confidence intervals](../reference/objects/scores/robot.json) · [Raw RGB-D, joint, command and contact records](../reference/objects/robot/)

### Anatomy of a regression

![Actual camera frames from layout 05](../reference/objects/failure.png)

After the first push in layout 05 both controllers were 96.34 mm from the goal. On stroke two the risk-aware controller chose a motion with lower predicted RMS (5.77 vs 8.03 mm) and made less progress. Its last prediction missed by 26.66 mm against a predicted RMS of 13.52 mm. The target ended 27.63 mm from the goal, compared with 9.32 mm for active control. These are measured distances to the goal. The RMS head predicts uncertainty about the next position, a different quantity. The [video](../reference/objects/franka.mp4) is the preselected first risk trial, layout 00. The comparison above uses archived decision frames from the largest active-to-risk regression.

## Reproduction

From the repository root, use a Python environment with NumPy, SciPy and Matplotlib. Training also requires PyTorch. The published run used PyTorch 2.11.0+cu128. The audit can run on CPU without Isaac Sim. The portable inference uses FP32, so use single-threaded BLAS for reproducible planning. The repository-wide PowerShell check includes this audit.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
python -m unittest discover -s tests -p "test_object*.py"
python -m object_lab.audit reference/objects
python tools/object_replay.py reference/objects
python tools/object_figure.py reference/objects
python tools/object_failure.py reference/objects
python -m object_lab.train reference/objects/training runs/retrained-objects --steps 36000
```

The audit checks packed training digests, shape separation, selected validation results and RMS gains. It verifies raw test recordings and reconstructs visual updates, predictions and robot decisions. Training inputs are 10 Hz arrays, with their own hashes in `training/packed.json`. The original 120 Hz training files are local only. Their generation metadata and original hashes are preserved in `training/manifest.json`. The test and robot archives retain the original measurements.

To regenerate fresh data, set `ISAAC_SIM_ROOT` to the local Isaac Sim installation. Use a new output directory for each run. A fresh physics or rendering run may differ slightly from the archived one. A fresh training run should fit its own validation scales.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/objects-new'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/dev" --batch-size 48 --splits val5 val3 armval train2 train3 train4 armtrain
python -m object_lab.model "$dest/dev" "$dest/training" val3 armval train2 train3 train4 armtrain
python -m object_lab.train "$dest/training" "$dest/model" --steps 36000
& $kit -B -u "$PWD/object_franka.py" --out "$dest/devarm" --model "$dest/model/weights.npz" --split dev --renders 6
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits test3 test5 long8 armtest
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --splits test5 --renders 6 --hz 5
Copy-Item "$dest/camera/atlas.json","$dest/camera/test5_camera.npz" -Destination "$dest/data"
& $kit -B -u "$PWD/object_franka.py" --out "$dest/robot" --model "$dest/model/weights.npz" --split test --renders 6 --studio
python -m object_lab.score "$dest"
python -m object_lab.diagnostics "$dest"
python tools/object_replay.py "$dest"
python tools/object_figure.py "$dest"
python tools/object_failure.py "$dest"
ffmpeg -framerate 15 -i "$dest/robot/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags +faststart "$dest/franka.mp4"
```

## Limits and next experiment

These simulations cover a restricted family of rigid shapes, calibrated overhead cameras, separated scans, color-coded instances and a prescribed planar pushing workspace. The robot does not infer arbitrary meshes or learn manipulation from raw pixels alone. Its identification relies on a simulated contact channel. A useful next comparison is a contact-constrained recurrent update with orientation-aware support height and calibration on multi-contact pushes. Reserve new shapes and layouts before tuning, and compare at equal action budgets with the same blind, fixed and active baselines.
