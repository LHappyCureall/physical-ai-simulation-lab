# V11 · Which way will it open?

[Download the offline viewer](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/motion/index.html) · [Test scorecard](../reference/motion/test/score.json) · [USD archive](../reference/motion/test/panels.zip) · [Protocol](MOTION_PROTOCOL.md) · [中文](README.zh-CN.md)

Three identical-looking fronts hide different joints. Pull each one briefly, estimate its guide and moving mass from five RGB-D frames, then run the resulting USD under a new force. This experiment connects V3's inverse dynamics with V10's physical tests. V10 supplied the joint type. Here the solver must infer it.

![First matched triplet at 200 ms and top-down trajectories from a separate 600 ms force sequence](../reference/motion/group.png)

The upper row shows the camera images at the end of the probe for group 0. The diagrams below show a second trial, starting again from rest. The grey curves are PhysX reference paths. The coloured lines join two tracked tags at the last tick. The red dashed estimate uses the right joint but fixes the moving mass at 1.1 kg.

## Experiment

We used six [development panels](../reference/motion/dev/score.json) to check the pipeline and [froze it on GitHub](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/5eb8dbc) before acquiring the other 24. The test set contains eight groups. A slider, a left hinge and a right hinge share the same visible dimensions and pose in each group. Panel mass varies independently.

A constant 3.6 N force acts at the centre of mass for 200 ms. A fixed camera records five colour and depth frames at 50 ms intervals. The [estimator](../scene_lab/motion_predict.py) receives only those frames, camera calibration and known apparatus constants. It extracts two tag locations, fits the joint and solves for mass using the response to the known force. No learning or parameter tuning takes place on the test split.

Isaac Sim loads the exported USDs and applies an off-axis force, followed by the reverse force and then 100 ms of unforced motion. We score the mean XY distance between simulated marker locations and those on the reference panel over 72 physics steps at 120 Hz, excluding the initial pose.

| Input and model | Correct joint and side | Abstentions | Mean error | Panels ≤5 mm |
| --- | ---: | ---: | ---: | ---: |
| Rest image, always assume a forward slide | 8/24 | 0 | 74.61 mm | 0/24 |
| 100 ms, fit joint | 9/24 | 15 | 63.37 mm | 2/24 |
| 200 ms, fit joint | 24/24 | 0 | 19.58 mm | 2/24 |
| 200 ms, fit joint and mass | 24/24 | 0 | **0.73 mm** | **24/24** |

The first three models use 1.1 kg. Abstentions count as incorrect and replay using the static model. At 100 ms only one of the 16 hinges gave enough evidence for the conservative angle cutoff. All eight sliders were identifiable. This comparison measures the two windows under the frozen rule. It does not establish an optimal observation time.

**Mass changed the outcome in every test case.** Holding the fitted geometry and joint fixed, estimating mass reduced mean error by 18.85 mm. The paired 95% bootstrap interval was 14.90–22.55 mm, resampling the eight matched groups. These results describe this particular apparatus and generator.

- The camera pipeline found 240/240 tags with mean XY error 0.309 mm.
- The eight estimated rail directions had mean angular error 0.263°. Mean pivot distance over 16 hinges was 1.47 mm.
- Mean absolute percentage mass error was 0.150%. The worst panel under the second force was case 003 with 1.38 mm mean marker error.
- Open the downloaded HTML locally. Case 002 shows a 100 ms abstention and a correctly inferred left hinge at 200 ms. Toggle the 200 ms fit to see how mass changes its travel. The two time controls operate on different experiments.

## What breaks when depth drifts?

After the primary evaluation, we ran a [sensitivity check](../scene_lab/motion_jitter.py) on the **same 24 panels**. We drew one independent Gaussian offset per depth frame with 2 mm standard deviation, rounded it to 0.1 mm and added it to all valid pixels in that frame. RGB, calibration, force, ground truth and estimator were unchanged. We refit the models and reran all 120 PhysX responses.

| Measurement | Original | [Perturbed](../reference/motion/jitter/sensitivity.json) |
| --- | ---: | ---: |
| Correct joint at 200 ms | 24/24 | 24/24 |
| Mean hinge pivot error | 1.47 mm | 8.54 mm |
| Mean absolute percentage mass error | 0.15% | 3.18% |
| Mean marker error after fitting mass | 0.73 mm | 4.17 mm |
| Panels within 5 mm | 24/24 | 16/24 |

Case 005, a slider, reached 9.07 mm error. In case 014 the mass fit slightly increased error from 1.11 to 1.14 mm. A correct label alone cannot certify a usable physical model. One synthetic perturbation per frame does not characterize a real sensor.

**Scope.** The mechanism has one frictionless degree of freedom and a known rectangular inertia model. The calibrated camera sees known-size, colour-coded tags. A prescribed force acts directly on the panel. The frame and handle are visual. This study does not evaluate robot grasping, unknown friction, occluded tags, real furniture or official 3DSceneBench tasks.

## Reproduction

Use the [analysis dependencies](../requirements.txt) with Python 3.12. The original runs used headless Isaac Sim 6.2.0-rc.14 on an RTX 4090 with CPU PhysX. Run commands from the repository root. The first checks work without the SDK. They extract tags from the archived frames, recompute the estimates, check the trajectory arrays and rescore the measured poses.

```powershell
python -m unittest discover -s tests -p "test_motion*.py"
python -m scene_lab.motion_score reference/motion/dev dev
python -m scene_lab.motion_score reference/motion/test test
python -m scene_lab.motion_jitter reference/motion/test reference/motion/jitter
python -m tools.motion_viewer reference/motion/test runs/v11.html
python -m tools.motion_figure reference/motion/test runs/group.png
```

Regenerate the primary test in fresh directories. For development use `dev` instead of `test` and fresh names. Set `ISAAC_SIM_ROOT` to the directory containing the simulator's Python launcher.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u scene_run.py pull test --out runs/pull
python -m scene_lab.motion_predict runs/pull/inputs runs/fit
& $kit -B -u scene_run.py replay test --predictions runs/fit --out runs/replay
python -m scene_lab.motion_score runs/report test --pack runs/pull runs/fit runs/replay
python -m scene_lab.motion_jitter runs/report runs/noisy-fit --estimate
& $kit -B -u scene_run.py replay test --predictions runs/noisy-fit --out runs/noisy-replay
python -m scene_lab.motion_jitter runs/report runs/noisy --pack runs/noisy-fit runs/noisy-replay
```

Each `inputs/NNN.npz` contains RGB, depth in 0.1 mm units, K and camera-to-bench T. The archive includes 120 standalone USD panels, one per case and branch. Open `002_identified.usda` to inspect the fitted joint, panel mass and collider. The external force schedule resides in [motion_protocol.py](../scene_lab/motion_protocol.py). The USDs start at rest. [replay.npz](../reference/motion/test/replay.npz) records the actual responses in reference, static, short, active and identified order. Poses are XYZ metres plus XYZW quaternions. Marker arrays are indexed by panel, branch, tick, tag and XY coordinate.
