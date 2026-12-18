# V14 · One sphere, two simultaneous contacts

[Watch the Franka stroke](../reference/graph/franka.mp4) · [Download the offline comparison](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/graph/replay.html) · [中文报告](README.zh-CN.md) · [Protocol](GRAPH_PROTOCOL.md) · [Weights and curves](../reference/graph/models/) · [Recorded states and pixels](../reference/graph/data/)

When one ball hits two neighbours at once, both contacts change the velocity of the same ball. Adding two independently predicted changes can send the entire group in the wrong direction. We tested whether solving for both impulses together would keep a forecast accurate through the next collisions.

**The joint solver made the largest difference in the first second.** On 96 six-sphere trials the mean error after a shared contact fell from 136.75 to 5.39 mm. A graph network reduced that mean to 5.19 mm. Over longer horizons, small timing differences still changed which objects collided.

[![Franka in Isaac Sim, six-body open-loop errors and the first second following shared contacts](../reference/graph/results.png)](../reference/graph/scores/star.json)

## Experiment

The [V13 diagnosis](IMPACT.md#inspect-a-failure) motivated three controlled launches. In the fork a moving ball strikes two slower neighbours. In the squeeze two incoming balls approach a common target. In the six-body test four neighbours converge on a hub while a sixth sphere can collide later. A launch is unforced for 400 ms, then the sphere receiving the force, its magnitude and direction change every 400 ms. The force reverses within a block.

We used local Isaac Sim 6.2.0-rc.14, CPU PhysX TGS, 120 Hz and 12 seconds per trajectory. The 3,072 training worlds and 144 validation worlds each contain four spheres. We [froze the code, protocol and selected weights](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/24e11e212d21f9087eb5bc71ac8d60ef58e9f744) before collecting 352 evaluation trajectories. The two four-sphere sets share 128 layouts with identical launch dynamics and block impulse budgets. The six-sphere set has 96 new layouts.

### How the predictor works

1. **Independent contacts.** The [V13 edge law](../impact_lab/rollout.py) takes mass, material categories, predicted geometry and relative velocity after force and drag. Its two outputs describe post-contact normal speed and within-tick displacement. The independent baseline adds each pair's contribution.
2. **Coupled impulses.** When a body has multiple neighbours or wall constraints, the [joint solver](../graph_lab/solver.py) builds the normal Jacobian J. The matrix J M⁻¹ Jᵀ describes how a normal impulse changes all separating velocities. After column normalization, 48 projected Jacobi iterations approximately solve for nonnegative velocity and displacement impulses. Off-diagonal terms link contacts that share a body. The joint branch includes every nearby constraint in that arena, including mild speculative contacts. A slow positive-gap constraint can therefore differ from an isolated V13 response.
3. **Contact graph.** Each near contact is a graph node. Two rounds of aggregation use signed couplings and their magnitudes. A learned residual corrects both impulse channels, then the model enforces nonnegative impulses and distributes each pair's contributions through the inverse masses. An isolated world takes the original V13 branch. The correction does not guarantee exact complementarity.
4. **Long-horizon estimate.** A second model learns how to weight the central path, mean, smoothed geometric median and arena centre from nine open-loop forecasts. Eight start with small perturbations. Per-frame projection corrects overlap without feeding the corrected positions back into the dynamics. This estimate can violate temporal continuity or momentum conservation.

| Stage on RTX 4090 | Inputs | Parameters | Updates | Selected validation checkpoint |
| --- | --- | ---: | ---: | --- |
| [Contact graph](../graph_lab/train.py) | [9,950 shared-contact steps](../reference/graph/training/) | 6,754 | 120,000 | [50,000](../reference/graph/models/train.json) at 237.53 mm over 12 s at 120 Hz |
| [Trajectory mixer](../impact_lab/mix_train.py) | 3,072 sets of nine paths, 120 time samples each | 1,540 | 30,000 | [3,000](../reference/graph/models/mix.json) at 195.70 mm over 12 s at 10 Hz |

The first loss compares velocity and displacement changes in body coordinates against single-step measurements. We select by full open-loop validation distance. The graph weights then stay fixed. The second stage optimizes the mean distance over complete 12-second forecasts plus 0.25 times the final distance. Checkpoint selection uses mean distance. Training used PyTorch 2.11.0 with CUDA 12.8.

## Held-out results

All distances below are in millimetres. The predictors receive initial XY positions and velocities, radii, masses, material categories and prescribed forces. Full-path errors average over all bodies and 1,440 future ticks. The V13 models are evaluated on these same recordings. Its mixer was originally trained for ten seconds, so the final two seconds are an extrapolation.

| Full 12-second error | [Four spheres, 200 ms](../reference/graph/scores/test.json) | [Four spheres, 25 ms](../reference/graph/scores/rapid.json) | [Six spheres, 200 ms](../reference/graph/scores/star.json) |
| --- | ---: | ---: | ---: |
| V13 independent contacts | 361.88 | 330.49 | 380.61 |
| Joint solver | 258.84 | 213.89 | 307.83 |
| Joint solver plus GNN | 256.31 | 210.73 | 308.92 |
| V13 nine-path estimate with projection | 321.26 | 307.70 | 334.69 |
| **V14 nine-path estimate with projection** | **208.84** | **180.26** | **248.42** |

V14's projected estimate improved on V13's by 112.42, 127.44 and 86.27 mm respectively. The paired 95% world bootstrap intervals were [104.08, 120.97], [116.96, 138.08] and [78.32, 94.14] mm. Each comparison combines the change of dynamics and the retrained mixer. At 12 seconds the V14 estimates still missed by **310.17, 297.00 and 330.19 mm**. For six spheres the last value is slightly higher than V13's 328.95 mm.

**The GNN alone has a smaller effect.** Relative to the joint solver, its 12-second gains were 2.53, 3.16 and −1.09 mm. All three 95% intervals included zero. The data support a benefit from coupling contacts but leave the extra benefit of the learned residual uncertain. Intervals use 5,000 paired resamples per set and do not capture retraining variability.

| First second after the first shared onset | Eligible | Independent | Joint | Joint + GNN | V14 fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four spheres, 200 ms | 126/128 | 90.97 | 2.66 | 2.08 | 2.10 |
| Four spheres, 25 ms | 126/128 | 91.04 | 2.54 | 1.88 | 1.90 |
| Six spheres, 200 ms | 96/96 | 136.75 | 5.39 | 5.19 | 5.21 |

We flagged a shared onset when a pair impulse began while a body was close to at least two constraints during the unforced launch. This proxy can include a nearby body with no actual impulse. The score starts at the resulting state and never resets to the observed collision. All trajectories remain in the full-path table.

**Revisiting V13.** The [57 earlier problem ticks](../reference/graph/scores/retrospective.json) used a different test. Each prediction started from the exact measured state immediately before contact. The largest single-body velocity error exceeded 50 mm/s on 21 ticks with V13, two with the joint solver and one with the GNN. Those examples motivated V14 and are retrospective.

## What the camera changed

The [observer](../graph_lab/camera.py) identifies paint colours, unprojects optical-axis depth with calibrated intrinsics and fits a known-radius sphere at a known height. Velocities use up to two preceding 30 Hz intervals. A missing measurement skips that refresh. Each prediction is scored **before** applying the observation at the same time.

### Replayed four-sphere worlds

The first eight layouts in each four-sphere set were [rendered again from measured poses](../reference/graph/data/rapid_preview.png) with an RTX camera. Each of eleven updates uses three frames ending at the whole second. A moving reference mark between arenas checks that the colour and depth buffers both show the intended frame. A depth cutoff removes the table and marker before archiving. These are simulated camera measurements of fixed trajectories. They cannot change the executed forces.

| 12-second mean error | GNN open loop | GNN with 1 Hz RGB-D | Usable body updates |
| --- | ---: | ---: | ---: |
| Four spheres, 200 ms | 237.05 | 8.76 | 352/352 |
| Four spheres, 25 ms | 166.74 | 5.38 | 352/352 |

The eight initial layouts are shared. Mean position measurement error was about 0.2 mm on both sets. Velocity could be much less accurate. The largest error was 1.03 m/s on the standard set. A difference across a collision can mix two directions of travel.

### Franka launch

[![Simulated Franka striking the yellow sphere](../reference/graph/launch.jpg)](../reference/graph/franka.mp4)

The [Panda](../graph_lab/franka.py) uses the earlier joint drives, inverse kinematics and calibrated overhead camera. A depth fit to the yellow sphere sets the approach. After aiming, the paddle follows a fixed stroke. Only drive targets move the arm. The [contact sensors](../reference/graph/data/launch.json) recorded a 0.195 N·s hand impulse at state 36. At state 89, the yellow sphere simultaneously delivered impulses of 0.094 and 0.101 N·s to the red and green spheres.

We recorded 186 synchronized RGB-D frames at 30 Hz and 1,481 physics states at 240 Hz. The third post-push frame at state 56 initializes every model from pixels, before the shared impact. The remaining 5.93 s are free motion in a smaller rectangular arena with 28 mm spheres.

| [One recorded stroke](../reference/graph/scores/arm.json) | Mean position error | Last tick | Updates after initialization |
| --- | ---: | ---: | ---: |
| Independent | 178.97 | 173.39 | 0 |
| Joint | 57.08 | 209.12 | 0 |
| GNN | 53.75 | 120.30 | 0 |
| GNN + 1 Hz RGB-D | 2.48 | 0.33 | 5 |
| GNN + 10 Hz RGB-D | 0.38 | 0.15 | 59 |

These numbers describe one simulated launch. The camera corrects predicted object state. No online arm replanning, hardware test, frictional rolling or unknown geometry is evaluated. Distinct paint colours and accurate calibration make the optical task easier. The uncompressed measurements used for scoring are in the [losslessly stored archive](../reference/graph/data/arm.npz).

**Try the offline player.** Open Franka and switch between RGB, depth and contact graph. The timeline starts at forecast initialization. Choose Shared to seek to the first contact interval. The player also shows the best, middle-ranked and worst GNN path from each evaluation set. In star-081 the GNN averages 391.21 mm compared with 345.82 mm for V13 independent contacts. Replay means use displayed 30 Hz samples. Reported scores use every physics tick.

## Reproduce

Use Python 3.12 with the [analysis packages](../requirements.txt) to score recorded states and pixels on CPU. The audit also checks raw archive digests, matched initial conditions and impulses, the graph training examples from validation, plus the arm and contact signals. Use fresh directories for each run.

```powershell
python -m unittest discover -s tests -p "test_graph*.py"
python -m graph_lab.audit reference/graph
python -m graph_lab.score reference/graph reference/graph/data runs/v14-scores
python -m graph_lab.viewer runs/v14-scores/examples runs/v14.html
python -m tools.graph_figure reference/graph runs/v14.png
$env:CHROME_CHANNEL = "msedge"
node tests/graph_replay.cjs
```

The last two lines are optional and require Playwright and an installed Chromium browser. The viewer is self-contained. Retrain the graph with [PyTorch](../requirements-world.txt) from the archived samples. Both training commands support `--device cpu`.

```powershell
$base = 'reference/impact/models/contact.npz'
python -m graph_lab.train reference/graph/training runs/graph-fit
python -m graph_lab.select reference/graph/training runs/graph-fit $base runs/graph-models
```

The full raw development run and intermediate nine-trajectory arrays stay local. Recreate them with Isaac Sim's Python for simulation and a separate interpreter for analysis. To reproduce the published contact training inputs from scratch, run the capture and graph extraction commands below before training and substitute `runs/graph-input` for the trainer's source.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u impact_generate.py --graph --out runs/graph-dev --splits val train --batch-size 48
if (!(Test-Path runs/graph-dev/complete.txt)) { throw "Development capture failed" }
python -m graph_lab.data runs/graph-dev runs/graph-input $base
python -m graph_lab.horizon runs/graph-dev runs/sets $base runs/graph-models/graph.npz
python -m impact_lab.mix_train runs/sets runs/graph-models --steps 30000
```

For new test and camera recordings use a local Panda arm asset as in [the earlier visual project](VISUAL.md). The optional studio camera saves JPEG frames for FFmpeg. Repeated simulations can differ in contact order due to precision, platform or solver version.

```powershell
& $kit -B -u impact_generate.py --graph --out runs/graph-test --splits test rapid star --batch-size 48
& $kit -B -u graph_atlas.py --out runs/atlas --data runs/graph-test --renders 8 --splits test rapid
& $kit -B -u graph_franka.py --out runs/panda14 --tail 180 --renders 4 --studio
foreach ($folder in 'runs/graph-test','runs/atlas','runs/panda14') {
    if (!(Test-Path "$folder/complete.txt")) { throw "Capture failed in $folder" }
}
Copy-Item runs/atlas/*_camera.npz,runs/atlas/atlas.json,runs/panda14/arm.npz,runs/panda14/launch.json -Destination runs/graph-test
python -m graph_lab.score reference/graph runs/graph-test runs/fresh-v14-scores
ffmpeg -framerate 30 -i runs/panda14/frames/%05d.jpg -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags +faststart runs/franka14.mp4
```
