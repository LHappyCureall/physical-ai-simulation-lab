# V7 · Motion you can inspect

[Offline 3D viewer](../reference/assets/index.html) · [Source code](../asset_lab/) · [Catalog and export tests](CATALOG.md)

The [Prana Labs example gallery](https://pranalab.ai/examples) poses three distinct physical problems. We built new models, control sequences, a viewer and measurements for each. All recordings come from a local headless Isaac Sim 6.2.0-rc.14 session with an RTX 4090. The [Prana Engine overview](https://pranalab.ai/world-simulation) describes a private pilot. These experiments use our own geometry and solvers, with no RealSim or vendor trajectories. They establish what the local implementation does. They cannot establish numerical parity across engines.

The viewer draws a triangle snapshot of each initial USD assembly. Analytic primitives are tessellated for display. Separating parts moves them for inspection only. The simulation tab plays the recording at 30 Hz and reads the selected signal from the same trace. The three players each contain 121 samples from 0 to 4 seconds, including both endpoints. Each physics tick lasts 1/120 s. At every fourth tick, time stops for four RTX render passes at 1280 × 720. The geometric inspection view and the recording have separate cameras.

## 01 · A moving sphere under a canopy

[Video](../reference/assets/canopy/demo.mp4) · [Trace](../reference/assets/canopy/trace.json) · [Solver](../asset_lab/canopy.py)

A 37 × 27 particle grid hangs between two fixed ends. A NumPy position-based solver runs inside Isaac Sim. It settles under gravity for two seconds, then integrates two substeps per tick. Four constraint iterations per substep enforce length, shear and bending constraints. A prescribed 180 mm radius sphere moves up and across. Its 5 mm contact skin guards the coarse grid. Only the cloth vertices respond. Furniture is visual, with no self-collision or force feedback to the probe.

The lowest vertex clearance reached the 0.001 mm contact tolerance on **55 of 121 samples**. The largest vertical lift above the settled shape was **345.83 mm**. At 4 s the root mean square vertex displacement was **0.496 mm**. The peak extension of the measured structural links was 8.35%. The collision overlay shows the contact shell and fabric surfaces.

## 02 · An opening lid, rotating platter and cueing arm

[Video](../reference/assets/player/demo.mp4) · [Trace](../reference/assets/player/trace.json) · [Joints and controls](../asset_lab/player.py)

Three PhysX revolute joints connect the moving assemblies to fixed world anchors. Position drives open the lid and cue the arm. A velocity drive spins up the platter. The controller returns the arm before the lid descends. Motion comes from measured body poses and velocities. The trace preserves the drive targets separately.

The lid reached **64.92°**, the arm **29.00°**, and the platter **33.33 rpm** over 1.258 turns. The audit checks pivot drift, peak angles and speed, return to rest and the clearance sequence. The stylus stays above the disc. The model does not attempt groove tracking or audio.

## 03 · Sliding planter with a flexible stem

[Video](../reference/assets/pepper/demo.mp4) · [Trace](../reference/assets/pepper/trace.json) · [Physics](../asset_lab/pepper.py) · [Fit and prediction](../reference/assets/pepper/sliding.json)

At 0.35 s and 1.90 s, equal and opposite velocity increments of 1.08 m/s act at the 2.05 kg body's centre of mass. Each corresponds to 2.214 N·s. PhysX resolves the base contact and slide. Measured changes in base velocity drive two damped oscillators at 1.96 and 4.3 Hz. The modal coordinates deform the stem, leaves and fruit. The plant has no collision response or reaction force on the pot.

The [first run](../reference/assets/failures/oversized_floor.json) failed. The planter origin sank **35.76 mm** below the floor, exceeding the 5 mm support tolerance. We separated the 100 m visual backdrop from the contact slab and changed the support to 4.4 × 1.6 × 0.24 m. We kept the threshold and repeated the run. The recorded X range was **142.45 mm**. Peak stem and leaf mode amplitudes were 62.38 and 14.13 mm. These are model coordinates, not individual leaf-tip measurements.

The [PyTorch study](../asset_lab/slide.py) fits one positive deceleration to the first 54 horizontal positions before 1.8 s. The fitted value was **3.970 m/s²**. A discrete model subtracts this deceleration from speed until the pot stops. Automatic differentiation runs through that calculation alone. It does not differentiate PhysX or recover an intrinsic material coefficient.

The forecast runs from the initial position through both known kicks. For displacement scoring each series uses its own last pre-reversal origin. Over the 64 reverse-kick samples, mean absolute displacement error was **0.102 mm**, compared with 135.83 mm for staying still. The simulator returned a final displacement of −142.34 mm. This narrow test reverses the same push on the same floor and pot.

## 04 · Editing and testing three assets

The [asset editor](CATALOG.md) implements the three categories offered in the [public playground](https://pranalab.ai/upload). A small command grammar sets dimensions and mass. The generator writes compound colliders, a centre of mass and inertia. The [three USDs](../reference/assets/catalog/) went through an actual drop and containment test. URDF coverage is structural. The gallery, editor and experiments run independently of external services.

## Reproduce

Use the analysis Python environment from the [main setup](../README.md) for verification. PyTorch is optional for the surrogate. To regenerate, set `ISAAC_SIM_ROOT` to the SDK directory containing `python.bat`. Use fresh run directories. FFmpeg with libx264 is required only for packaging.

```powershell
python -m asset_lab.audit reference/assets
python -m asset_lab.slide reference/assets/pepper/trace.json --check

$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
foreach ($name in 'canopy','player','pepper','catalog') {
    & $kit -B -u asset_run.py $name --out "runs/v7_$name"
    if ($LASTEXITCODE -or !(Test-Path "runs/v7_$name/complete.txt")) { throw $name }
}
python tools/asset_video.py runs/v7_canopy runs/gallery/canopy --frame 54
python tools/asset_video.py runs/v7_player runs/gallery/player --frame 60
python tools/asset_video.py runs/v7_pepper runs/gallery/pepper --frame 17
python -m asset_lab.slide runs/gallery/pepper/trace.json
python -m asset_lab.drop runs/v7_catalog
python tools/asset_viewer.py runs/gallery runs/gallery/index.html
```

The checked-in manifest covers recordings, geometry, the failed trace, catalog files and the slide report. The HTML is derived from these recordings and can be rebuilt with `python tools/asset_viewer.py`. The optional Playwright tests in [asset_viewer.cjs](../tests/asset_viewer.cjs) and [catalog_preview.cjs](../tests/catalog_preview.cjs) check offline playback, interaction and downloads in Chromium. Actual RGB values can vary with the renderer and driver.
