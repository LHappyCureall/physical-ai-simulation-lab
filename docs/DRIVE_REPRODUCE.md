# V77–V80 · Reproduce the Franka study

[Benchmark](DRIVE_RESULTS.md) · [Contact model](DRIVE_WORLD.md) · [Learning](DRIVE_LEARNING.md) · [Controller](DRIVE_CONTROL.md) · [Films](DRIVE_VIDEO.md)

## Start with one question

Would the robot pick the same stroke if its model had predicted a different travel distance? Open [the V80 viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive) and choose **Model changed the push**. Switch the scoring rule below the top views. The solid arrow is the recorded command. The dashed arrow shows a different selection when one exists. Only one of these commands was executed. For two physical outcomes from a common restart, use the V79 branch viewer below the forecast table.

## Recount the study with standard Python

Download the [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v80-review.zip). From the same folder run these commands with Python 3.10 or newer. Give the CSV a new filename.

```sh
python v80-review.zip
python v80-review.zip --csv pairs.csv
```

Extract the ZIP to open `inspect.html`. It works offline. The checker recomputes counts, planner times and rotation statistics from individual entries for 216 main executions and 60 ablation runs. A full checkout is needed for the underlying physics traces and camera replay.

## Audit all steps in a checkout

Use the [analysis environment and C++17 verifier](../CONTRIBUTING.md). Work in the repository root. The reference environment used PyTorch 2.11.0 with CUDA 12.8. The joint model and its gradient tests use CPU double precision. Full decision replay needs CUDA to reproduce the recorded GPU flags. The optional CPU screening path supports local development. FFmpeg encodes the videos. The training commands rebuild models and compare them with published checkpoints. The validation commands never fit on V80 test data. Set the two thread variables before launching Python.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_drive*.py'
python -m drive_lab.travel
python -m drive_lab.windows
python -m drive_lab.fit
python -m drive_lab.momentum --historical
python -m drive_lab.branch_score reference/drive/branches
python -m drive_lab.train --stage seed
python -m drive_lab.train --stage round1
python -m drive_lab.train --stage round2
python -m drive_lab.train --audit
python -m drive_lab.train --control
python -m drive_lab.acquisition
python -m drive_lab.promotion
python -m drive_lab.score reference/drive
python -m drive_lab.score_report reference/drive
python -m drive_lab.margins reference/drive
python -m drive_lab.score_replay reference/drive
python -m drive_lab.score_rollout reference/drive
python -m drive_lab.travel_audit
python -m drive_lab.sweep
python -m drive_lab.momentum
python -m drive_lab.policy_audit reference/drive
```

For a single sensor replay add `--block paired --split low --case 0 --mode full` to the score_replay command. The replay checks recorded decisions and feedback. Wall-clock time comes from the original planning calls.

## Collect new trials with frozen checkpoints

These commands use [Isaac Sim and Franka](PANDA.md) with your own assets. Edit the launcher path. Pick an unused output tree. The reference host used an RTX 4090, one Isaac Sim instance at a time for qualification and evaluation, two during acquisition, CPU rigid-body physics at 240 Hz and feedback at 7.5 or 15 Hz when enabled. The script below runs serially. Reset variability, rendering load and CPU scheduling can affect outcomes and timings.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/drive-new'
$models = 'reference/drive/learning'
foreach ($block in 'round1','round2','qualify') {
    $stage = @{round1='seed'; round2='round1'; qualify='round2'}[$block]
    foreach ($s in 'low','high') {
        & $sim -B -u drive_franka.py $block --out "$root/$block/$s" --split $s --model "$models/$stage/weights.npz" --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $block/$s" }
    }
}
python -m drive_lab.promotion --root $root --publish
```

To collect the independent comparison alone, define the same three variables and run the following. Each controller receives its own camera data. The optional studio camera records the first full-policy case per family. The offline publisher checks a fresh result directory before writing scores.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u drive_franka.py paired --out "$root/paired/$s" --split $s --model "$models/round2/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Main test failed for $s" }
}
foreach ($s in 'low','high','west','east') {
    & $sim -B -u drive_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/round2/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed for $s" }
}
python -m drive_lab.score $root --publish
python -m drive_lab.score_replay $root --publish
python -m drive_lab.score_rollout $root --publish
python -m drive_lab.score_report $root
python -m drive_lab.score_figure $root
python -m drive_lab.travel_audit --root $root --publish
```

Use `--publish` once per new report. For a separate single-controller run the paired launcher accepts `--champion`. This reads the **reference** promotion file. The full study explicitly runs both controllers, independent of promotion. See [film selection](DRIVE_VIDEO.md) for paired re-rendering and the FFmpeg requirements.

## Measure maximum forward travel in simulation

Run the additional [range test](DRIVE_CONTROL.md#physical-range-test) on a complete new paired capture. The script reads archived states from the sibling `paired` directory. Its forced commands may overshoot and move a neighbor. They are for simulation only. These executions never enter the success, timing or promotion statistics.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u drive_sweep.py --out "$root/sweep/$s" --split $s --model reference/drive/travel/weights.npz --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Travel check failed for $s" }
}
python -m drive_lab.sweep --root $root --publish
```

## Retrain with your own experience

Use a separate checkout with the older archives through V76 and an empty `reference/drive`. The model and audit paths assume that location. Use new test layouts if you tune the policy after seeing outcomes.

1. Verify the V74 windows and source measurements with `python -m stage_lab.windows`. Fit V77 using `python -m drive_lab.travel --publish`. Generate V78 windows and train using `python -m drive_lab.windows --publish` and `python -m drive_lab.fit --publish`. Check [model transfer](DRIVE_WORLD.md) before using any new observations.
2. Collect all V79 physical branches following [the restart guide](DRIVE_LEARNING.md) and publish their return audit in `reference/drive/branches`. The seed optimizer uses these 20 pairs and 56 earlier interventions.
3. Run `python -m drive_lab.train --stage seed --publish`. Set `$root = 'reference/drive'` and execute the capture loop one block at a time. After acquiring round one, train with `--stage round1 --publish`. Repeat for round two. Each round writes the candidate and records whether it was retained. Use the retained weights for the next block.
4. Run the two training diagnostics with `--audit --publish` and `--control --publish`. Collect qualification with the frozen weights and publish the acquisition and promotion audits. Run the paired and ablation blocks after the promotion decision. Add `--publish` once to each of the travel, momentum and policy diagnostics after the scores are ready.
5. For video generation and website export, see [films](DRIVE_VIDEO.md) and [website](WEBSITE.md#v80-evidence).

[Architecture](DRIVE_CONTROL.md) · [World model](DRIVE_WORLD.md) · [Replay checks](DRIVE_RESULTS.md)
