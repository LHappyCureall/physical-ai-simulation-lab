# Probe to Push · Franka protocol

**Question**  After one exploratory stroke, how accurately can an agent estimate two hidden physical parameters and move a slider to a target? Both policies see the same type of RGB-D input. They have the same motion budget. Each episode starts with a fresh reset. The block stays where it comes to rest between actions.

## Where the information comes from

| Signal | Resolution | Consumer |
|---|---|---|
| Top RGB and distance to the image plane | 640 × 360, 60 Hz during probe, 10 Hz during pushes, plus endpoints | Yellow top-face mask, metric back-projection, position feedback |
| Hand–block normal force from PhysX | 240 Hz, filtered to that pair | Positive X impulses for system identification and contact checks |
| Panda joint state and hand pose | Physics step | Approach and logging |
| Block transform and velocity, mass and pair friction | Physics step or reset | Calibration, recording and scoring only during evaluation |
| Oblique camera | Demo only, 960 × 540, 30 Hz plus events | Video |

The RGB-D camera looks down from (0.62, 0, 0.92) m. Its focal length is 640 pixels. `vision.locate` gates the yellow pixels by depth, removes isolated points, fits a rotated rectangle and checks expected coverage. The 100 × 80 × 20 mm slider, 100 mm table height, colour and calibration are known. Occlusion can remove detections. A lost endpoint stops the policy. Multiple renders at a frozen physics step allow image buffers to update. Residual image delay and quantization can still affect the fit.

## Probe and fit

The Panda carries a 24 × 52 × 14 mm paddle. Joint targets follow damped least-squares inverse kinematics with rate limiting. The arm uses force drives with gravity disabled for its links. The slider is a free rigid body with gravity, no artificial damping and zero restitution. The table material has zero friction, the slider material has twice the nominal coefficient and the physics engine averages the pair. Static and dynamic coefficients are equal.

From RGB-D the agent estimates a centre, approaches 48 mm short of contact and commands a 78 mm half-cosine stroke with nominal peak speed 0.54 m/s. This is a reference speed. The joint drives determine the realized trajectory. There are no commanded forces on the block or post-probe resets. After the stroke the agent waits 139 more physics steps.

For each step of duration $h=1/240$ s, use the measured positive X impulse $J_k$ to predict forward sliding from rest.

$$v_{k+1}=\max(0,v_k+J_k/m-\mu g h),\qquad x_{k+1}=x_k+h v_{k+1}.$$

The adaptive estimator fits mass, effective sliding friction and an initial X offset at the camera timestamps. A coarse search over the product of mass and friction initializes a robust bounded least-squares solve. It rejects rank loss, bound hits, condition numbers above 100 or residual RMS above 2 mm. A purely visual trajectory without a known input cannot in general separate impulse from mass. This experiment assumes access to a simulated pair force signal. It does not establish that a wrist sensor provides the same signal.

## Choose a stroke

1. Seed 713 gives 24 calibration configurations spanning position, mass and friction. Seven commanded speeds per configuration yield [168 observations](../reference/franka/calibration.csv) from known start positions. Calibration uses no camera. For each speed a ridge regression predicts friction times travel from position, mass, friction and squared normalized friction.
2. Both policies aim for the observed initial X plus 140 mm. **Prior** uses median calibration mass and friction throughout. **Adaptive** substitutes the probe estimates. The planner clips inputs to the calibration mass and friction ranges, interpolates the response over discrete feasible stroke durations and selects the closest predicted travel. The observation after each stroke updates the remaining distance.
3. The planner prefers a single push. It splits a gap exceeding the predicted maximum by over 4 mm, then replans from the new image. It stops when within the forward tolerance, beyond the target, or unable to improve. It can execute at most two follow-up pushes. No policy can pull back an overshoot.

## Paired evaluation

The three development cases and the demo are excluded. The [test plan](../reference/franka/plan.json) uses seed 20261217 and two draws in each of six mass/friction strata. The order of policies alternates across pairs. The test starts cover X from 435 to 480 mm and Y from −55 to 55 mm. Some X positions fall below the range of the calibration sweep. The two simulations can differ slightly due to solver and renderer variation.

The referee checks final displacement relative to the **true initial centre**. Success requires X within 12 mm of +140 mm, Y drift at most 10 mm, linear speed below 10 mm/s at each of the last 24 physics samples, a valid probe and at least one follow-up stroke, each with over 0.001 N·s of positive X impulse, and no abort. Report all cases including misses. The small sample describes this fixture only. This comparison measures the joint value of the fitted parameters. It cannot isolate how much each one helps independently.

After the timing investigation, a [confirmation set](../reference/franka/confirm/plan.json) was drawn with seed 20261218 and the same six strata. All 12 material pairs are new. Run `confirm` in place of `test` to reproduce the design. The repeat and confirmation use identical motion and filtering rules.

## Camera timing investigation

The [first run](../reference/franka/initial/summary.json) used three render passes at each observation. That was the original default and its plan predates the `renders` field. On some moving probes, the measured X was closer to the previous camera sample's simulated X. The [repeat](../reference/franka/summary.json) used five render passes per observation and the same 12 cases, policy code, motion budget, fitting thresholds and calibration. Both runs used six passes to locate the initial target. The physics clock stays frozen while rendering. The simulator time attached to a frame is the request time. Exposure latency was not independently instrumented.

This change was chosen after inspecting the first run. The repeat measures an engineering fix on known cases. GPU load and renderer scheduling were uncontrolled, so differences cannot be attributed solely to the extra passes. A fresh randomized cohort and reliable exposure timestamps would be useful follow-up tests. The original misses remain in the [paired data](../reference/franka/paired.csv).

In the [offline inspector](../reference/franka/inspect.html), select **03 → Online identification → Probe**, then step to 250 ms. The block has moved about 29 mm in both simulations. The first image reports 23.6 mm at that time and the repeat reports 28.6 mm. In the CSV, `current_rms_mm` and `previous_rms_mm` compare the probe detection to reference X at the current and previous requested camera ticks. Both are computed on detected frames with current X velocity above 0.1 m/s. These are retrospective diagnostics. The controller receives no reference position.

## Inspect recorded data

Each `NN_policy/result.json` holds the commanded speeds, fit if used, original observation, impulses, reference labels and scores. Each `strokeI/trace.npz` contains SI units.

| Array | Contents |
|---|---|
| `state` | Rows at step 0 through final. Columns 0–2 block XYZ, 3–6 quaternion XYZW, 7–12 linear and angular velocity, 13–15 tool position, 16–24 nine joint positions |
| `forces` | XYZ normal pair forces for transitions from step k to k + 1 |
| `vision` | Request time in seconds, estimated XYZ of the top centre, coverage quality. NaN indicates a missed detection |
| `approach` | Pair forces during repositioning before the stroke |
| `speed` | Nominal peak command in m/s |

The verifier can recompute the policy and outcomes from these traces. A small set of RGB-D frames supports detector checks. Full raw camera streams are excluded. New runs store sampled keyframes and traces locally. All data here come from simulation.

## Run on a new machine

Follow [Panda setup](PANDA.md) first. From the repository root in PowerShell with `ISAAC_SIM_ROOT` set, run each job in a fresh output directory. The SDK Python runs the simulator. An analysis Python with [requirements.txt](../requirements.txt) runs verification and video composition.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u .\franka_run.py smoke --out runs/smoke
& $kit -B -u .\franka_run.py pilot --out runs/pilot
& $kit -B -u .\franka_run.py test --out runs/test
python -m probe_push.franka_verify runs/test --write
```

Each successful simulation writes `complete.txt`. The paired test defaults to five passes and the published calibration. Add `--renders 3` and use another output directory to try the original setting. To refit on a fresh response sweep use the following commands.

```powershell
& $kit -B -u .\franka_run.py calibrate --out runs/sweep
& $kit -B -u .\franka_run.py test --calibration runs/sweep/calibration.csv --out runs/fresh
python -m probe_push.franka_verify runs/fresh --write
```

For a separate demonstration with a second camera and non-colliding goal markers, install FFmpeg with libx264 on PATH. The compositor displays each recorded frame once, at 12 fps. It reports peak force magnitude between saved frames. The image-based offset on screen can differ from the referee score.

```powershell
& $kit -B -u .\franka_run.py demo --out runs/demo
python tools/franka_video.py runs/demo runs/demo.mp4
```

To regenerate the comparison plot, CSV and interactive page from the two saved runs, use the analysis environment.

```powershell
python tools/franka_report.py reference/franka
python tools/franka_inspector.py reference/franka
```

The optional browser test `node tests/inspector.cjs` uses Playwright with Chromium. Set `CHROME_CHANNEL=chrome` to use an existing Chrome installation.
