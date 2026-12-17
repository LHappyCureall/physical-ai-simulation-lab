# V4 · Can a learned contact rule scale to more objects?

[Offline comparison](../reference/world/replay.html) · [Training log](../reference/world/learning.json) · [Rollout tuning](../reference/world/unroll.json) · [Full test scores](../reference/world/summary.json)

In the offline comparison select **6 objects → Case 00**. At 3 seconds the graph model's average centre error is 4.8 mm and the independent baseline's is 226.6 mm. At 6 seconds the order reverses, with 391.9 and 378.0 mm respectively. Drag the time cursor to see how a small trajectory difference changes later contacts. The viewer includes the first four cases per object count. The reported averages include all 192 test cases.

![Training and open-loop prediction error across horizons](../reference/world/forecast.png)

## What is learned

Each object has position, velocity, mass and radius. At test time the model receives the true initial state, fixed attributes and the planned sequence of impulses. It predicts positions and velocities for 180 steps, feeding predictions back into the next step. Its initial previous state is a copy of the first state. There are no future observations or contact labels in the rollout.

1. Apply the known external impulse to the velocity. Construct one undirected edge for each approaching pair that comes within 18 mm of surface contact under linear extrapolation over one frame.
2. A shared 8 → 48 → 48 → 3 network with SiLU activations predicts whether the pair collides, an impulse gain in (0, 2) and a fractional time within the step. Its eight inputs encode closest separation, current gap, normal and tangential motion, summed radii, reduced mass, change in relative velocity since the previous state and time of closest approach.
3. The predicted time gives a normal along the extrapolated line between centres. Multiply closing speed along that normal by reduced mass and the learned gain. If the contact logit is positive, apply equal and opposite impulses and adjust positions for the remaining fraction of the frame. Sum contributions from all candidate edges. This preserves total linear momentum for pair interactions up to floating-point rounding.
4. Reflect at the walls with the known restitution. The baseline uses the same impulse, free-flight and wall code with all pair messages removed. It is a deliberately simple ablation. This comparison does not establish superiority over an analytic pair-collision solver.

The [graph model](../world_lab/model.py) has 2,931 trainable parameters. It is a state-based hybrid simulator for planar, frictionless spheres. It assumes known geometry, mass, action timing and persistent object identity. It does not infer arbitrary objects from video. V4 uses a separate PhysX scene from the Franka experiments.

## Dataset and training

[The generator](../world_lab/physx.py) uses 240 Hz CPU PhysX with eight substeps per saved frame, zero gravity and damping, restitution 0.8 and a square arena with inner width 1.2 m. Radii range from 35 to 65 mm, mass from 120 to 380 g. Initial speeds range from 0.2 to 0.9 m/s. In 75% of draws a random pair initially aims at each other. The scheduled impulses can change those trajectories. At frames 0, 30, 60, 90, 120 and 150 one randomly selected body receives a random planar impulse of 0.025–0.07 N·s.

| Split | Objects per world | Worlds per count | Total worlds |
|---|---|---:|---:|
| Train | 2, 3, 4 | 256 | 768 |
| Validation | 3, 4 | 48 | 96 |
| Test | 4, 6, 8 | 64 | 192 |

The [manifest](../reference/world/data/manifest.json) records split seeds, shapes, simulator settings and hashes. Each file stores `state[B,181,N,4]` in X, Y, VX, VY order, `attrs[B,N,2]` in mass, radius order and `action[B,180,N,2]` with the X and Y impulses for the interval starting at each frame. SI units throughout. There are 190,080 world transitions across all splits.

**Stage 1** uses 100,000 AdamW updates with 256 sampled edges per update. From training snapshots, the change in momentum after subtracting the external impulse gives supervision. The displacement residual estimates impact time. Edges whose net momentum residual suggests simultaneous contact are excluded from this supervised stage. The 4,378 examples include 1,671 impacts. The loss combines binary contact detection with gain and time regression on impacts. Every 2,500 updates the model predicts the first 90 frames in the validation worlds. The best checkpoint was step 60,000 at 21.13 mm mean displacement error.

**Stage 2** starts from that checkpoint. Each of four stages runs 500 updates, increasing the prediction window from 4 to 8, 16 and 32 steps. The loss penalizes position and velocity errors over the entire segment with a logarithmic penalty. Its gradients flow through dynamics for selected contacts. Hard contact decisions are discrete. Validation includes the starting weights and every 100th update. Step 1,800 was best at 18.57 mm. The reported model uses that checkpoint. Later updates did not improve the validation score.

## Held-out rollouts

All values below are mean Euclidean centre errors in millimetres. A horizon column averages over worlds and object identities at that frame. ADE also averages over all 180 prediction frames. Lower is better.

| Objects | Model 1 s | Model 3 s | Model 6 s | Baseline 6 s | Model ADE | Baseline ADE |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 5.28 | 81.67 | 290.30 | 466.49 | 106.75 | 360.24 |
| 6 | 11.47 | 135.60 | 437.29 | 517.41 | 173.14 | 370.51 |
| 8 | 9.06 | 162.68 | 459.76 | 542.92 | 187.04 | 400.83 |

The error grows considerably over six seconds. In the eight-object set the worst predicted overlap of two spheres is 23.40 mm. Pair messages are summed within a frame without resolving every possible ordering of simultaneous collisions. One seed per split, approximate walls and teacher-derived labels constrain interpretation. The experiment measures transfer to larger object counts within one family of materials and shapes.

## Reproduce

Run from the repository root with Python 3.12. The offline audit needs NumPy. Training and inference use PyTorch on CPU. The recorded runs used PyTorch 2.11.0 with one CPU thread. The reference files include the original data, frozen weights, metrics and logs. Mutable optimizer checkpoints stay in local run directories.

```powershell
python -m world_lab.audit reference/world
python -m pip install -r requirements-world.txt
python -m world_lab.evaluate reference/world/data reference/world reference/world --check
python -m world_lab.train reference/world/data runs/edges
python -m world_lab.unroll reference/world/data runs/edges runs/unrolled
python -m world_lab.evaluate reference/world/data runs/unrolled runs/eval
python -m world_lab.audit runs/eval --write
python tools/world_replay.py runs/eval runs/eval/replay.html
```

To resume an interrupted training job append `--resume` to the corresponding training command with the same directory, dataset and settings. Stage 1 accepts `--steps` as the total budget. Stage 2 uses `--period` for the number of updates per window. Both save optimizer state, weights, RNG state and training history in `latest.pt` at validation boundaries. Only resume from your own trusted checkpoints. Fresh runs require unused output directories. Small numerical differences can lead to different discrete impacts.

To regenerate the physical scenes, point `ISAAC_SIM_ROOT` at an Isaac Sim 6.2 installation and use its Python launcher. Then substitute `runs/worlds` for `reference/world/data` throughout a fresh training run. The default scale includes all splits.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u .\world_generate.py --out runs/worlds
```

Use `--smoke` in a separate directory for a short generator check. The offline audit requires at least 64 test worlds per count. To redraw the figure from the published logs, run `python tools/world_figure.py reference/world`.
