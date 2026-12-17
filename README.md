# Physical AI Simulation Lab

**What can a robot learn from one push, and how long can it predict what happens next?**

[Franka video · 10 s](reference/franka/demo.mp4) · [Contact inspector](reference/franka/inspect.html) · [Multi-object replay](reference/world/replay.html) · [中文说明](docs/README.zh-CN.md)

[![Franka Panda pushing a slider in Isaac Sim with overhead RGB-D, identification and measured contact force](reference/franka/demo.png)](reference/franka/demo.mp4)

A Franka Panda locates a slider, probes it with a paddle, estimates mass and sliding friction, then chooses up to two more pushes. On **12 new test sliders**, the adaptive controller reached the target **12 times**, compared with **4** for a fixed-parameter controller. Both used the same visual feedback, probe and action budget. The video shows a separate demonstration recorded in Isaac Sim.

## V2–V3 · Closing the loop through contact

The camera sees colour and depth. A PhysX sensor measures the normal force between the hand and slider. The agent fits a friction model to motion and impulse. A response model learned from 168 calibration strokes selects a speed. The arm follows joint targets. The object stays where it lands after every push.

The goal is 140 mm forward. Success requires X error within 12 mm, lateral drift within 10 mm, contact on every stroke, at least one follow-up push and a stopped slider. X errors below are mean absolute errors including failures.

| Paired experiment | Fixed prior | Online fit | Prior X error | Online X error |
|---|---:|---:|---:|---:|
| [Initial run · three render passes](reference/franka/initial/summary.json) | 4/12 | 1/12 | 14.17 mm | 20.27 mm |
| [Same sliders · five passes](reference/franka/summary.json) | 4/12 | 12/12 | 14.00 mm | 1.12 mm |
| [New sliders · five passes](reference/franka/confirm/summary.json) | 4/12 | 12/12 | 14.23 mm | 1.77 mm |

**The first run failed despite detecting every frame.** Some moving observations were closer to the preceding camera sample. Increasing the render passes while physics was paused reduced probe X error from 1.06 to 0.24 mm on the same cases. The second run informed the fix assessment. The third used a new seed and unchanged settings. GPU load was uncontrolled and exposure time was not directly measured.

On the new sliders, mean absolute percentage errors were **6.78% for mass** and **3.08% for friction**. The sensor recorded contact on all 62 strokes. The setup assumes known object shape and colour, calibrated RGB-D and simulated pair forces. These small, controlled experiments have not been validated on hardware.

![Signed landing errors across all first-run and repeated cases](reference/franka/paired.png)

[Protocol and reproduction](docs/FRANKA.md) · [Robot setup](docs/PANDA.md) · [Vision](probe_push/vision.py) · [Identification](probe_push/contact_id.py) · [Planner](probe_push/franka_policy.py) · [Offline verifier](probe_push/franka_verify.py)

## V4 · Multi-object world model

A shared neural network predicts how pairs of moving spheres exchange momentum. It trains on two to four objects and rolls forward for six seconds from initial state, known object properties and scheduled impulses. This is a separate simulation task. The model uses object states and analytic wall dynamics.

The training run used **100,000 edge updates and 2,000 multi-step updates**. Across 64 held-out eight-object worlds, mean position error grew from **9.06 mm at 1 s** to **459.76 mm at 6 s**. The baseline that ignores pair contacts reached 542.92 mm at 6 s. The replay includes cases where a small timing error changes the next collision.

[![Validation curves and multi-object error growth](reference/world/forecast.png)](docs/WORLD_MODEL.md)

[Training recipe and all results](docs/WORLD_MODEL.md) · [Graph dynamics](world_lab/model.py) · [Weights](reference/world/best.npz) · [Dataset](reference/world/data/) · [Interactive replay](reference/world/replay.html)

## V1 · When a learned estimator fails

The first study isolates the inverse problem with a known force pulse, noisy displacement measurements and **8,064 target pushes** across Isaac Sim and MuJoCo. A learned estimator hit 284/288 in-range targets and 4/144 heavier, rougher targets. Reconstructing the motion helps identify when to fall back to an inverse solver.

[Study](PROBE_TO_PUSH.md) · [One-page PDF](output/pdf/Probe-to-Push.pdf) · [Interactive replay](reference/replay.html) · [Trial-level CSV](reference/trials.csv)

## Verify without a simulator

Download a linked HTML file and open it locally to inspect recordings. For a full audit, clone the repository and run the following from its root with Python 3.12. The four simulation stages use separate datasets and scoring rules.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m probe_push.verify reference
python -m probe_push.franka_verify reference/franka/initial
python -m probe_push.franka_verify reference/franka
python -m probe_push.franka_verify reference/franka/confirm
python -m world_lab.audit reference/world
```

On Windows, `.\run.ps1 -Mode Verify` groups these checks. PyTorch is optional for auditing recorded data. Install [training dependencies](requirements-world.txt) to include the graph tests and regenerate model predictions. Fresh simulations use the separate Isaac Sim Python launcher. See the linked protocols for commands. Robot meshes and generated robot USDs stay local.

This independent project was inspired by the physical response tasks in [Prana Labs’ 3DSceneBench](https://pranalabs.github.io/3DSceneBench/). All experiments use custom scenes and metrics. The numbers here are specific to this repository.
