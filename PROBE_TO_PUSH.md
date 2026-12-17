# Probe to Push · V1

**Can an agent tell how hard to push an unfamiliar block after watching it move for 300 ms?**

[Lab home](README.md) · [One-page study](output/pdf/Probe-to-Push.pdf) · [Offline replay](reference/replay.html) · [Trial data](reference/trials.csv) · [中文说明](docs/V1.zh-CN.md)

A network trained on Isaac Sim probes hit **284 of 288** targets for new objects inside its training range. It hit **4 of 144** for heavier, rougher blocks. A numerical inverse solver using the same noisy measurements hit **144 of 144**. The follow-up tests whether a simple check can catch this failure before taking the next action.

![Follow-up experiment results on 192 fresh blocks in Isaac Sim and MuJoCo](reference/results.png)

## Watch a failure

Download [replay.html](reference/replay.html) and open it locally. It contains both experiments, two simulators and 8,064 recorded target pushes. No server or simulator is required for playback.

1. Select **01 · One probe → Heavy → OOD-001 → 350 mm**. The network chooses 11.52 N and stops 108.2 mm short. The physics fit chooses 13.75 N and overshoots by 3.3 mm.
2. Select **02 · Robustness → Light → light-001 → 350 mm**. The original network misses by 34.6 mm and the wider model by 52.1 mm. The check sends this probe to the solver, reducing error to 5.2 mm.
3. Switch to **MuJoCo** to see what changes with a new observation and a new simulated push. Use **Next MLP miss** to inspect failures without selecting successful examples by hand.

For a four-lane 3D replay, open [ID-001.usda](reference/ID-001.usda) or [OOD-001.usda](reference/OOD-001.usda) in Isaac Sim. Select the camera `/World/Overview` and press Play. These animated USDs reproduce recorded X positions at 60 Hz. The simulation code creates fresh dynamic stages separately.

## What the experiment measures

[3DSceneBench](https://pranalabs.github.io/3DSceneBench/) tests how objects in generated rooms respond to actions. Its [verification protocol](https://github.com/PranaLabs/3DSceneBench/blob/main/docs/reference/VERIFIERS.md#42-response) distinguishes tasks sensitive to unobserved mass and friction. This independent study asks what one extra interaction reveals about those quantities. It gives the estimator noisy measurements of the object it will control. This differs from the [official benchmark](https://github.com/PranaLabs/3DSceneBench), where the reference room stays hidden. All results here are from custom scenes.

- **Generate.** Isaac Sim's AppFramework loads the PhysX tensor backend and runs up to 128 parallel lanes on CPU. Each free rigid box receives a 5 N center-of-mass pulse for 50 ms. Geometry and appearance stay fixed. The model gets 18 X displacements at 60 Hz with independent Gaussian noise of 0.5 mm standard deviation.
- **Learn.** A NumPy multilayer perceptron (MLP) maps the positions and four polynomial-fit features to log mass and log friction. It has 802 parameters. Use synthetic labels on 384 training objects and choose the lowest log MSE on 64 validation objects across 900 epochs. Freeze weights before testing.
- **Act.** Apply one common controller to the estimates. Reset the object before each target push to 180, 350 or 550 mm. At 3 s the center must be within ±20 mm and 3D speed must stay at or below 10 mm/s for the last 100 ms.
- **Check.** Compare the measured probe with the trajectory predicted by a discrete friction model. Above the validation cutoff of 0.645 mm RMS, replace the network estimate with constrained least squares. The check uses the same probe, without another interaction.

### Experiment 01 · Hidden parameters

| Estimator | In range, hits | Mean error | Heavy and rough, hits | Mean error |
|---|---:|---:|---:|---:|
| Training medians, no probe | 26/288 | 205.90 mm | 0/144 | 280.63 mm |
| MLP | 284/288 | 3.40 mm | 4/144 | 79.19 mm |
| Physics fit | 286/288 | 3.01 mm | 144/144 | 1.04 mm |
| True parameters | 288/288 | 0.006 mm | 144/144 | 0.005 mm |

PhysX absolute errors include misses. On heavy blocks the network's mean absolute percentage error was 30.6% for friction and 8.0% for mass. The oracle uses the same finite-pulse planner. [Pre-run design and equations](docs/PROTOCOL.md)

### Experiment 02 · A new cohort after observing the failure

A second network uses the same training budget over a wider parameter range. The heavy group now falls **inside** that range. The light, slippery group falls outside both ranges. The 192 test blocks are new.

On light blocks the check improved the original model from 50/144 to 134/144, a paired difference of **58.3 percentage points** (95% bootstrap interval 48.6 to 68.1, resampling 48 blocks with their three goals). All shifted blocks triggered the solver. The improvement therefore comes from physics fitting. Always fitting physics matched the checked model on both shifted groups and hit two more in-range targets. The check avoided 79 of 192 fits in PhysX. End-to-end latency was not measured. [Follow-up design](docs/FOLLOWUP.md)

### Transfer and numerical checks

Both networks trained in PhysX only. Fresh MuJoCo observations used identical object parameters and noise samples. The largest difference in the 12 follow-up hit counts was one. In a separate replay of 432 unchanged PhysX network commands, the two engines' final displacements differed by 0.378 mm on average and at most 0.796 mm. Replaying 108 fixed commands at 120 and 480 Hz changed PhysX endpoints by at most 0.063 mm relative to 240 Hz. [Results with intervals, per-goal counts and diagnostics](reference/summary.json)

The two engines share a simple flat-contact setup. One seed per experiment, a known pulse, direct displacement sensing and fixed shape limit generalization. The force acts directly on a rigid body. The [Franka follow-up](docs/FRANKA.md) introduces camera sensing and robot contact. Novel geometry and real hardware remain untested.

## Run locally

Use Python 3.12 and NumPy 2.x for the first two commands. The first checks both V1 studies independently. The second uses the frozen network and a JSON array of 18 displacements in millimetres. For the full unit tests install [requirements.txt](requirements.txt) first.

```powershell
python -m probe_push.verify reference
python -m probe_push.predict examples/light_001_mm.json --target-mm 350
python -m unittest discover -s tests -v
node tests/replay.mjs
```

Node is optional. The last command tests the replay data and handlers with a DOM test double. The MuJoCo tests skip if that engine is absent.

For a fresh simulation, use a separate Python 3.12 analysis environment with [these dependencies](requirements.txt) and an installed Windows Isaac Sim SDK. The reference setup used Isaac Sim 6.2.0-rc.14, PhysX extension 110.4.4 and MuJoCo 3.12.0. Keep Kit's bundled Python environment unchanged.

```powershell
python -m pip install -r requirements.txt
$env:PROBE_PYTHON = (Get-Command python).Source
$env:ISAAC_SIM_ROOT = 'C:\path\to\isaac-sim'
.\run.ps1 -Mode Verify
.\run.ps1 -Mode Smoke
.\run.ps1 -Mode Full
```

Adjust the SDK location for your machine. The launcher also recognizes a local Miniconda environment called `orcalab`. Full mode writes a new `runs/run_...` directory. It trains both estimators, scores both engines, audits full trajectories, builds the HTML and figure, then checks every USD block position using OpenUSD. The launcher fails on missing completion markers because Kit can exit cleanly after an initialization error.

The [reference folder](reference/) contains compact traces, weights, SHA-256 hashes of frozen training artifacts, learning curves and per-trial outcomes. Full-rate position and velocity arrays stay in the local run directory. Compact traces store the full 60 Hz X path and the 240 Hz velocity tail. Fixed-command and timestep audits store endpoint summaries. The [independent verifier](probe_push/verify.py) refits the features and inverse model and recomputes the hit counts. A second full run on the reference machine reproduced the model files and trial CSV byte for byte.

To regenerate the portable reports use `python -m probe_push.report reference` and `python -m probe_push.figure reference`. The optional reference brief uses `python docs/brief.py` with ReportLab and Windows Segoe UI fonts.

## Implementation

| Component | Source |
|---|---|
| Scene, contact materials, tensor forces and state | [PhysX](probe_push/physx_backend.py) · [MuJoCo](probe_push/mujoco_backend.py) |
| Learned and numerical estimators | [Network](probe_push/network.py) · [Inverse dynamics](probe_push/control.py) |
| Splits, training, action replay, fallback and transfer | [First experiment](probe_push/experiment.py) · [Follow-up](probe_push/followup.py) |
| Deployment example and auditing | [Predict](probe_push/predict.py) · [Verify](probe_push/verify.py) |
| Recorded trajectory views | [USD](probe_push/usd_replay.py) · [Web and CSV](probe_push/report.py) |
