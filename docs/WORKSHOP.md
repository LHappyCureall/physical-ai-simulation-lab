# V8 · Can a reconstructed crate hold a ball?

[Views and USD](../reference/bay/) · [Measured results](../reference/bay/metrics.json) · [Reconstruction](../asset_lab/recover.py) · [Isaac Sim experiment](../asset_lab/bay.py) · [Audit](../asset_lab/bay_audit.py)

![The held-out camera cannot distinguish the open crate from an invisible obstruction. The ball can.](../reference/bay/study.png)

## What this tests

In [3DSceneBench](https://github.com/PranaLabs/3DSceneBench), a coding agent builds one simulated room for many uses. The grader compares the submission to the reference room across hidden views, spatial structure and physical tasks. This small study borrows the idea of a functional test. It isolates a failure that a visual comparison can miss.

We generated an original workshop arrangement, fit three known asset templates from two calibrated depth images, then ran three parallel copies in a single Isaac Sim session. All three got the same ball release and crate velocity change. The third copy has the same visual surfaces as the second and an additional hidden collision box occupying the crate opening. The three views of each version serve distinct roles. Only the first two source images enter the fit. One shared held-out camera pose is used for comparisons.

| Observed quantity | Source | Reconstructed | Reconstructed with invisible plug |
|---|---:|---:|---:|
| Foreground IoU against source | 1 | 0.9979 | 0.9979 |
| Mean absolute RGB channel error on foreground union, out of 255 | 0 | 3.23 | 3.01 |
| Crate travel after push | 51.12 mm | 51.12 mm | 51.12 mm |
| Final ball centre above exterior base | 54.25 mm | 54.25 mm | 385.00 mm |
| Stages completed in order | 2/2 | 2/2 | 0/2 |

The filled control actually had a slightly lower RGB error. Small RTX image differences are expected. A ball resting on a hidden lid does not count as loaded, even if the box and ball then move together.

## Reconstruction and information boundary

The [source assembly](../reference/bay/source.usda) is generated from dimensions different from the defaults in the [asset editor](CATALOG.md). Each NPZ includes 960 × 540 RGB, optical-axis depth in metres, intrinsics `K` and camera-to-world transform `T`. The optical frame has X right, Y down, Z forward. Pixel centres are offset by half a pixel. The renderer is Isaac Sim RTX. Invalid depths and points at or below 10 mm above the support plane are excluded.

The fitter receives only the two frame dictionaries. It deprojects valid depth samples, separates objects along X, estimates top height and footprint bounds, and ranks objects by height. RGB is retained for inspection and appearance comparison. It supplies no category labels. The category order, upright pose, alignment, Z=0 plane and isolated footprints are assumptions. The catalog supplies shape details, mass and material appearance. The public reference parameters are used by the renderer and audit. No external room, learned detector or autonomous scene-building agent is involved.

Across three objects and nine dimensions the mean absolute error was **0.422 mm**, with a maximum of **1.232 mm**. The mean planar centre error was **0.453 mm**. One clean, calibrated arrangement with strong priors cannot establish performance on new categories, arbitrary rotations, clutter or real imagery.

## Physical test

The [recovered USD assembly](../reference/bay/recovered.usda) references three sibling USD files. Keep them together. The test harness adds a horizontal support, the camera, lighting, materials and a 90 g ball of radius 35 mm. The filled control also gets a hidden box spanning 90% of each footprint dimension and the full crate height. The three copies are translated in X to avoid mutual contact. The exported trajectories contain the world offsets and 361 samples at 120 Hz, starting after the simulator reset. Each body has position followed by an XYZW quaternion. Body order is crate, table, shelf, ball.

- **Balance** checks the three assets for less than 3 mm of displacement through the first second.
- **Response** measures displacement following a +0.74 m/s velocity change at the first tick after 1 s. The sanity interval is 25–100 mm.
- **Containment** requires the sphere to lie inside the side walls and below the rim for all samples from 0.75 to 1 s. The audit accounts for the moving and rotating crate, base thickness and payload radius.
- **Retention** requires containment throughout the following two seconds. Any first-stage failure earns zero stages. All bodies must settle to within 2 mm of the final position over the last 60 samples.

These checks are local diagnostics inspired by the four functionality levels. This is a scripted impulse test. There is no manipulator in this scene. For the physically actuated Franka results, see [contact control](FRANKA.md) and [visual collision forecasts](VISUAL.md).

## What remains different from the benchmark

The [official protocol](https://github.com/PranaLabs/3DSceneBench#how-the-world-is-graded) uses full rooms, a separate reference and a common grader. This repository has no official submissions, hidden tasks or equivalent three-score ratings. The three asset studies in [V7](ASSETS.md) follow the separate product gallery. Running the official mini benchmark would require the agent to produce its prescribed MuJoCo scene with the permitted inputs. These USD files and local scores cannot be submitted as equivalent results.

## Reproduce

For offline verification, install the main analysis requirements. For regeneration, use the Isaac Sim SDK that ran the [V7 experiments](ASSETS.md). Use a new directory.

```powershell
python -m asset_lab.bay_audit reference/bay
& "$env:ISAAC_SIM_ROOT\python.bat" -B -u asset_run.py bay --out runs/workshop
python -m asset_lab.bay_audit runs/workshop --write
python tools/bay_figure.py runs/workshop runs/workshop/study.png
```

The offline audit repeats the fit, checks the regenerated USD files, verifies the camera split and computes each stage from the measured transforms. It also checks file hashes against `metrics.json`. Use `--write` only for new captures.
