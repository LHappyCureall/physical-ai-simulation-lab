# V5 and V6 · Forecasting a chain of collisions

[Franka video](../reference/visual/franka/demo.mp4) · [Offline trajectory viewer](../reference/visual/replay.html) · [Confirmation scores](../reference/visual/confirm/comparison.json) · [中文](README.zh-CN.md)

How far can a model predict after the first impact, and how much does a new observation help? V5 models translation, spin and contact in a mixed four-body scene. V6 starts from RGB-D tracks and supports either an uninterrupted forecast or periodic camera updates. All experiments use Isaac Sim. The Franka recording is a single transfer example.

![Mean centre error after the onset of a contact chain](../reference/visual/results.png)

## What the experiments found

The first test contained 128 held-out worlds, of which 107 contained an ordered chain. Multi-step training improved validation error but **increased** mean post-chain error from 122.35 to 126.65 mm in this test. The experiments then added a 16-trajectory point forecast and a control with the same camera schedule. The [frozen implementation](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/0f53a22) preceded evaluation on another 128 worlds with a new seed. The second cohort had 114 qualifying worlds.

Each cell below gives mean position error in millimetres after chain onset. Within each world, average Euclidean centre distances over all four objects and all qualifying frames. Each world has equal weight. The model trajectories in the first three rows use no observations after frame 3. With feedback, the system predicts **before** using the measurement at each update, and the next prediction starts from a re-estimated state.

| Prediction method | Later RGB-D | First test | Confirmation | Franka launch |
|---|---:|---:|---:|---:|
| One-step supervision | None | 122.35 | 123.03 | 39.86 |
| Multi-step tuning | None | 126.65 | 121.32 | 74.08 |
| Geometric median of 16 trajectories | None | 108.28 | 109.95 | 64.39 |
| Multi-step with known materials | 2 Hz | 4.95 | 5.04 | 4.34 |
| Damped free flight with known materials | 10 Hz | 1.81 | 1.86 | 1.82 |
| Multi-step with known materials | 10 Hz | 1.02 | 1.04 | 0.69 |
| Multi-step with inferred materials | 10 Hz | 1.03 | 1.06 | 0.95 |
| Multi-step with mean material | 10 Hz | 1.05 | 1.07 | 0.80 |

**Open loop.** On the confirmation set, the median reduced post-chain error by 13.08 mm relative to one-step training, with a 95% paired bootstrap interval of 9.01–17.10 mm. The 16 forecasts combine two checkpoints with eight perturbed four-frame histories. Four random draws and their negatives perturb positions by 0.2 mm standard deviation and box angles by 0.004 radians. Ten iterations approximate the geometric median per object and time. It is a point estimate under uncertainty. Its centres can overlap, and it provides no single dynamically consistent path. The median's mean error at frame 120 was still 148.25 mm across all 128 confirmation scenes.

**Feedback.** At 10 Hz, the learned transition reduced post-chain error by 0.82 mm relative to damped free flight using the same observer, with a 95% interval of 0.75–0.90 mm. Frequent measurement is responsible for much of the reduction relative to open loop. At this update rate each forecast is one to three frames ahead. These are short predictions over a four-second sequence. Intervals use 5,000 resamples of paired worlds.

**Material inference.** The recurrent classifier receives only causal motion features, object geometry and timing. Its final three-way accuracy was 80.47% on 512 objects in the confirmation set. Classifying every object into the largest class would give 35.16%. It correctly classified only one of four objects in the Franka recording. The known-material models use the mass, friction and restitution catalogue assignments directly. The inferred-material version uses a probability-weighted mixture of three presets. This measures identification within a small catalogue, without independently recovering three continuous properties.

[First test](../reference/visual/test/summary.json) · [Confirmation](../reference/visual/confirm/summary.json) · [Material results](../reference/visual/confirm/feedback.json) · [Robot results](../reference/visual/franka/comparison.json)

## Scene, sensors and the scoring clock

The arena is 560 × 300 mm. The footprints are a yellow 72 × 46 mm rectangle, a red 58 mm disc, a green 56 mm square and a purple 50 mm disc. All bodies are 20 mm high. The tabletop mimics an air-hockey fixture. Gravity is disabled for the sliders, Z translation and roll/pitch are locked, and in-plane translation and yaw remain dynamic. Contact friction acts at walls and between bodies. There is no sliding friction against a floor. Linear and angular damping are 0.08. The wall uses friction 0.10 and restitution 0.80. Contact properties are averaged.

| Preset | Mass in g | Static and dynamic friction | Restitution |
|---|---:|---:|---:|
| 0 | 120 | 0.06 | 0.92 |
| 1 | 180 | 0.23 | 0.72 |
| 2 | 240 | 0.40 | 0.48 |

These are synthetic material presets. Each scene contains at least two. The same colour identifies a body across frames and does not determine its material. Geometry and identity are known. The [sampler](../visual_lab/physx.py) favours nearly aligned starts in 72% of draws and random placements otherwise. CPU PhysX integrates at 240 Hz. Every eight steps the recorder saves a 30 Hz state and the sum of per-pair normal impulse magnitudes. Walls and paddle are excluded from pair counts.

A contact onset is a transition above 0.001 N·s following an inactive interval. Continuing contact counts once. An **ordered chain** occurs when two different pairs share a body and the second onset follows the first by 1–15 frames. This rule records temporal adjacency and does not prove causation. Simultaneous impacts do not establish order. Onsets during the four-frame initialization are excluded. Scoring begins at the frame reached by the second event and continues through frame 120. Full-scene ADE also includes non-chain worlds and averages frames 4–120.

| Split | PhysX worlds | RTX tracks | Seed |
|---|---:|---:|---:|
| Training | 1,536 | First 128 | 2026121850 |
| Validation | 128 | First 64 | 2026121851 |
| Test | 128 | All 128 | 2026121852 |
| Confirmation | 128 | All 128 | 2026121853 |

The [RTX renderer](../visual_lab/atlas.py) replays the simulated body transforms in an 8 × 8 grid at frozen physics times. A single calibrated perspective camera supplies 256 × 144 crops. RGB and depth are rendered at frames 0, 1, 2, 3 and every third frame through 120. Depth is distance to the image plane in millimetres. The [tracker](../visual_lab/vision.py) uses colour, top-plane depth, calibrated rays and visible edges. It fits discs and oriented boxes. Disc spin is visually ambiguous. In the confirmation set all 22,016 requested detections were present, with 0.258 mm mean centre error. This is a controlled overhead view with distinct paints.

The [Franka runner](../visual_lab/franka.py) uses the Panda inverse kinematics, paddle and 640 × 360 overhead camera from V3. The agent aims from the initial RGB-D detection, commands a 78 mm stroke, then lifts the tool. It never writes an object pose during the launch. The paddle transferred 0.129 N·s. The recording has 138 frames. Its evaluation crop begins at source frame 3, includes the last paddle impulse ending at local frame 2 and starts forecasting from local frame 3 before the first inter-object impact. No future paddle command is needed in the free forecast. The video shows the actual recorded camera views and contact telemetry. The HTML visualizes recorded and predicted poses.

## Training and inputs

| Component | Updates | Selected step | Selection rule |
|---|---:|---:|---|
| [Contact graph](../visual_lab/train.py) | 120,000 | 75,000 | Lowest validation displacement error over 60 frames |
| [Visual state encoder](../visual_lab/observer.py) | 20,000 | 17,000 | Lowest validation velocity error |
| [Rollout tuning](../visual_lab/unroll.py) | 2,000 | 500 | Mean of full and post-chain validation displacement errors |
| [Material GRU](../visual_lab/material.py) | 4,000 | 3,750 | Lowest validation cross-entropy |

The contact network processes unordered body pairs and wall candidates. It uses oriented support distances, relative velocity, yaw symmetry and material descriptors. It predicts contact, linear and angular changes and when the impact takes effect. Internal linear impulses are equal and opposite before velocity limits. Boundary clamping and speed limits keep divergent rollouts finite. They do not enforce nonpenetration. The 6,214-parameter network learned from 175,215 candidate edges, including 26,992 positive examples. Ambiguous contacts can be excluded from edge supervision. Rollout scoring keeps all outcomes.

The visual model predicts object states and uses a geometric RGB-D front end. It does not synthesize images. Four successive detections supply a finite-difference estimate and learned correction. Validation selected a residual weight of 0.25 from six candidates. Velocity error was 22.52 mm/s compared with 22.87 mm/s for direct differencing and 23.70 mm/s for the full correction. Missing initialization causes an explicit failure. The material GRU uses observed tracks for 128 training worlds and simulated positions with 0.25 mm noise for the remaining training worlds. Its updates are causal.

Multi-step tuning uses windows of 3, 6, 12, 18 and 24 steps, with 400 updates each. Half of each minibatch starts near training contacts, half from estimated RGB-D states. The 500th update performed best. The candidate comparison occurred entirely on validation data. The selected model did not consistently improve open-loop accuracy over the original contact model. The main remaining challenges are long-range divergence, occlusion, unseen shapes, surface friction and transfer to hardware.

## Verify or reproduce

Use a Python 3.12 analysis environment. NumPy is sufficient to verify the stored results. The audit regenerates initial conditions, checks simulator and tracker hashes, reruns the detector on sample pixels, confirms the robot contact and recomputes metrics. It checks internal consistency. To rebuild predictions from model weights install [training dependencies](../requirements-world.txt). The published files include physics states, sensor outputs, tracks, selected RGB-D images, model weights and learning histories. Full raw camera streams, robot meshes and optimizer checkpoints stay local.

```powershell
python -m visual_lab.audit reference/visual
python -m pip install -r requirements-world.txt
$r = "reference/visual"
python -m visual_lab.evaluate "$r/data" "$r/tracks" "$r/models" $r --robot "$r/franka/launch.npz" --check
python -m visual_lab.evaluate "$r/fresh/data" "$r/fresh/tracks" "$r/models" $r --check
foreach ($group in "test","confirm","franka") {
    python -m visual_lab.ensemble "$r/$group" --models "$r/models" --check
}
```

For fresh CPU training on the archived scenes, use empty destination directories. To resume an interrupted stage add `--resume` to that command with its original paths and settings. Validation checkpoints contain model, optimizer and random generator state. Use trusted checkpoints only. CPU arithmetic and discrete impact decisions can cause different results on another platform.

```powershell
$r = "reference/visual"
python -m visual_lab.train "$r/data" runs/edges
python -m visual_lab.observer "$r/data" "$r/tracks" runs/observer
python -m visual_lab.material "$r/data" "$r/tracks" runs/material
python -m visual_lab.unroll "$r/data" "$r/tracks" runs/edges runs/observer runs/tuned
New-Item -ItemType Directory -Path runs/models
Copy-Item runs/edges/best.npz,runs/observer/observer.npz,runs/material/material.npz,runs/tuned/tuned.npz -Destination runs/models
python -m visual_lab.evaluate "$r/data" "$r/tracks" runs/models runs/eval --robot "$r/franka/launch.npz"
python -m visual_lab.evaluate "$r/fresh/data" "$r/fresh/tracks" runs/models runs/eval
foreach ($group in "test","confirm","franka") {
    python -m visual_lab.ensemble "runs/eval/$group" --models runs/models
}
python tools/visual_replay.py runs/eval runs/eval/replay.html
```

For a fresh simulation, use the separate Isaac Sim SDK launcher and [Panda setup](PANDA.md). The reference used Isaac Sim 6.2.0-rc.14. The CPU generator and RTX camera jobs write completion markers. The video compositor needs FFmpeg with libx264.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT "python.bat"
& $kit -B -u v5_generate.py --out runs/mixed
& $kit -B -u v6_render.py --data runs/mixed --out runs/images
python -m visual_lab.track runs/images runs/tracks
& $kit -B -u v5_generate.py --confirm --out runs/confirmation
& $kit -B -u v6_render.py --data runs/confirmation --out runs/new_images
python -m visual_lab.track runs/new_images runs/new_tracks
& $kit -B -u franka_visual.py --out runs/launch --studio
python tools/visual_video.py runs/launch runs/launch.mp4
```

For the fresh launch, supply `--robot runs/launch/raw.npz` to the evaluation command. To use fresh scenes substitute each new physics and track directory in the corresponding training and evaluation commands. Keep calibration, identity ordering and camera schedule consistent.
