# V81–V84 · Reproduce the Franka study

[Benchmark](BOUND_RESULTS.md) · [Contact model](BOUND_WORLD.md) · [Learning](BOUND_LEARNING.md) · [Controller](BOUND_CONTROL.md) · [Films](BOUND_VIDEO.md)

## Start with one question

Would the robot pick the same stroke if the target rotated differently in the forecast? Open [the V84 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#bound) and choose **V82 changed the push**. Switch the scoring rule below the top views. The solid arrow is the recorded command. The dashed arrow shows a different selection when one exists. Only the solid command ran in the original trial. For two physical outcomes from a common restart, use the V83 branch viewer below the forecast table.

## Recount the study with standard Python

Download the [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v84-review.zip). From the same folder run these commands with Python 3.10 or newer. Give the CSV a new filename.

```sh
python v84-review.zip
python v84-review.zip --csv pairs.csv
```

Extract the ZIP to open `inspect.html`. It works offline. The checker recomputes counts, planner times and rotation statistics from individual entries for 216 main executions and 60 ablation runs. A full checkout is needed for the underlying physics traces and camera replay.

## Audit all steps in a checkout

Use the [analysis environment and C++17 verifier](../CONTRIBUTING.md). Work in the repository root. The reference environment used PyTorch 2.11.0 with CUDA 12.8. The joint model and its gradient tests use CPU double precision. Full decision replay needs CUDA to reproduce the recorded GPU flags. The optional CPU screening path supports local development. FFmpeg encodes the videos. The training commands rebuild models and compare them with published checkpoints. The validation commands never fit on V84 test data. Set the two thread variables before launching Python.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_bound*.py'
python -m bound_lab.travel --control
python -m bound_lab.travel
python -m bound_lab.windows
python -m bound_lab.fit
python -m bound_lab.momentum --historical
python -m bound_lab.branch_score reference/bound/branches
python -m bound_lab.train
python -m bound_lab.score reference/bound
python -m bound_lab.score_report reference/bound
python -m bound_lab.score_replay reference/bound
python -m bound_lab.score_rollout reference/bound
python -m bound_lab.crossing
python -m bound_lab.sweep
python -m bound_lab.momentum
python -m bound_lab.policy_audit reference/bound
python -m bound_lab.contrast
```

For a single sensor replay add `--block paired --split low --case 0 --mode full` to the score_replay command. The replay checks recorded decisions and feedback. Wall-clock time comes from the original planning calls.

## Collect new trials with frozen checkpoints

These commands use [Isaac Sim and Franka](PANDA.md) with your own assets. Edit the launcher path. Pick an unused output tree. The reference host used an RTX 4090, one Isaac Sim instance at a time during control tests and CPU rigid-body physics at 240 Hz. RGB-D corrections run at 7.5 or 15 Hz when enabled. Each arm receives its own camera data. Reset variability and system load can affect scores and timings. The studio option records the first full-controller trial per family.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/bound-new'
$models = 'reference/bound/learning'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u bound_franka.py paired --out "$root/paired/$s" --split $s --model "$models/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Main test failed for $s" }
}
foreach ($s in 'low','high','west','east') {
    & $sim -B -u bound_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed for $s" }
}
python -m bound_lab.score $root --publish
python -m bound_lab.crossing --root $root --publish
python -m bound_lab.score_replay $root --publish
python -m bound_lab.score_rollout $root --publish
python -m bound_lab.score_report $root
python -m bound_lab.score_figure $root
```

Use `--publish` once per new report. See [film selection](BOUND_VIDEO.md) for paired re-rendering and the FFmpeg requirements.

## Measure maximum forward travel in simulation

Run the additional [range test](BOUND_CONTROL.md#physical-range-test) on a complete new paired capture. The script reads archived states from the sibling `paired` directory. Its forced commands may overshoot and move a neighbor. They are for simulation only. These executions never enter the success, timing or promotion statistics.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u bound_sweep.py --out "$root/sweep/$s" --split $s --model reference/bound/travel/bound.npz --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Travel check failed for $s" }
}
python -m bound_lab.sweep --root $root --publish
```

## Execute both sides of each checkpoint disagreement

After the paired scores and policy audit exist, the following script derives every changed first action from the verified candidate sets. A new controller dataset can have a different number of changes. The trial reuses the initial part of the recorded run and restores the body and joint states from immediately before the disputed push. The next push is open-loop in both branches.

```powershell
python -m bound_lab.policy_audit $root --publish
foreach ($s in 'low','high','west','east') {
    & $sim -B -u bound_contrast.py --out "$root/contrast/$s" --split $s --model reference/bound/travel/bound.npz --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Command replay failed for $s" }
}
python -m bound_lab.contrast --root $root --publish
```

## Retrain with your own experience

Use a separate checkout with the older archives through V80 and an empty `reference/bound`. The model and audit paths assume that location. Use new test layouts if you tune the policy after seeing outcomes.

1. Run the travel fit commands above with `--publish` once for the control and once for the augmented model. The risk weights use only the earlier archives.
2. Rebuild the [V82 model](BOUND_WORLD.md) using `bound_lab.windows`, `bound_lab.fit` and `bound_lab.momentum --historical` with `--publish` once each.
3. Follow the [V83 restart and training guide](BOUND_LEARNING.md). Freeze the retained policy before starting paired and ablation captures. Retraining on these evaluation layouts requires a new test cohort.
4. Use `$root = 'reference/bound'` in the capture loops above. Run the range and command comparisons and add `--publish` once to the momentum audit when the scores are ready.
5. Generate the [movies](BOUND_VIDEO.md) and [website](WEBSITE.md#v84-evidence).

[Controller](BOUND_CONTROL.md) · [Model](BOUND_WORLD.md) · [Independent results](BOUND_RESULTS.md)
