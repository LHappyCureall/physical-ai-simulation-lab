# Physical AI lab course

**Why can a more accurate physical solver still lead to a missed push?** Work from one noisy slider observation to an audit of 208 recorded Franka trials. You can finish the seven labs with Python 3.10 or newer and its standard library.

[Download labs.zip](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/tutorials/labs.zip) · [Experiment index](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/EXPERIMENTS.md) · [Reuse](REUSE.md)

## Start in the download folder

```sh
python labs.zip
python labs.zip 4 --stiffness 100
```

The first command runs seven numerical exercises. It ends with `PASS  7/7 labs` when the checks complete. A controller may fail a simulated task while the numerical checks pass. The second command runs only the contact solver.

For the lesson text and editable source, unpack the ZIP into an empty folder.

```sh
python -m zipfile -e labs.zip labs
cd labs
python lab.py 1
python lab.py 1 --help
```

Open the individual Markdown files in that folder. In a repository checkout, start in `tutorials/` and use the same `python lab.py` commands. Replace `python` with `python3` or `py -3` if needed. The labs require neither network access nor a simulator. Links to the full project are optional.

## Choose a question

| Lab | Project stages | What you will check |
|---|---|---|
| [01 · Identify mass and friction from a push](01-identification.md) | V1–V4 | Which observations separate two unknown physical parameters? |
| [02 · Reconstruct a scene from RGB-D](02-rgbd.md) | V5–V10 | Can a reconstruction with 99% voxel overlap still block a probe? |
| [03 · Predict collisions and rotation](03-rotation.md) | V11–V18 | How does inertia error turn into yaw drift? |
| [04 · Solve contact with Newton–Krylov](04-newton-krylov.md) | V19–V24 | How many Krylov iterations does a body block save? |
| [05 · Differentiate through a contact solve](05-adjoint.md) | V25–V30 | When does a finite difference cross a contact switch? |
| [06 · Plan and replan a Franka push](06-mpc.md) | V31–V40 | Can an updated action model compensate for a short push? |
| [07 · Audit paired Franka trials](07-paired-trials.md) | V41–V48 | Did the faster controller meet the placement and drift limits? |

Each lesson has a runnable experiment, a numerical prediction to check, an exercise, limitations and links to the research implementation. The version ranges trace the research questions. Some lessons borrow a numerical technique introduced in a later stage.

## What counts as evidence?

**Labs 1–6 are teaching models.** Their constants, synthetic inputs and outputs illustrate the mathematics. Their numbers are unsuitable as Isaac Sim benchmarks. Lab 4 implements the nonlinear solve and Lab 5 differentiates that exact implementation.

**Lab 7 uses recorded Isaac Sim measurements.** It rescans one complete 240 Hz trajectory and rescores summaries from all 104 paired layouts. The reported search times came from the original machine. No model checkpoint or robot hardware is needed.

## Rebuild or verify

```sh
python build.py
python build.py --check
```

The builder writes a new `labs.zip` from an explicit list of local files. The check compares its members to the source. A full checkout also permits `python build.py --refresh` to recompute the compact data from [the Franka starter](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/franka-starter.zip). Run that command from `tutorials/`. After extracting the archive elsewhere, the included data suffice for a normal build.

The original lesson code and text use MIT terms. The measured data have a separate [reuse scope](REUSE.md).
