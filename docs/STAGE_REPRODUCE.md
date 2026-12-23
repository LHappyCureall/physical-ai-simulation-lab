# V73–V76 · Reproduce the Franka study

[Benchmark](STAGE_RESULTS.md) · [Contact model](STAGE_WORLD.md) · [Learning](STAGE_LEARNING.md) · [Controller](STAGE_CONTROL.md) · [Films](STAGE_VIDEO.md)

## Start with one question

Could the arm still approach the target after its fourth push? In the [interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage), choose **Push 4 access**. Compare the predicted openings with the next measured grid, then choose an unexecuted alternative. The second grid disappears because a forecast has no measured outcome for that alternative. The **Four-step forecasts** button selects cases in which the arm issued all four commands after the probe. The error table keeps the post-probe observation fixed, while the cyan path above is replanned from new observations.

## Recount the study with standard Python

Download the [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v76-review.zip). From the same folder run these commands with Python 3.10 or newer. Give the CSV a new filename.

```sh
python v76-review.zip
python v76-review.zip --csv pairs.csv
```

Extract the ZIP to open `inspect.html`. It works offline. The checker recomputes counts, planner times and rotation statistics from individual entries for 216 main executions and 60 ablation runs. A full checkout is needed for the underlying physics traces and camera replay.

## Audit all steps in a checkout

Use the [analysis environment and C++17 verifier](../CONTRIBUTING.md). Work in the repository root. The reference environment used PyTorch 2.11.0 with CUDA 12.8. The joint model and its gradient tests use CPU double precision. Full decision replay needs CUDA to reproduce the recorded GPU flags. The optional CPU screening path supports local development. FFmpeg encodes the videos. The training commands rebuild models and compare them with published checkpoints. The validation commands never fit on V76 test data. Set the two thread variables before launching Python.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_stage*.py'
python -m stage_lab.windows
python -m stage_lab.fit
python -m stage_lab.train --stage seed
python -m stage_lab.train --stage round1
python -m stage_lab.train --stage round2
python -m stage_lab.train --audit
python -m stage_lab.train --control
python -m stage_lab.acquisition
python -m stage_lab.promotion
python -m stage_lab.score reference/stage
python -m stage_lab.score_report reference/stage
python -m stage_lab.score_replay reference/stage
python -m stage_lab.score_rollout reference/stage
python -m stage_lab.access
python -m stage_lab.approach
python -m stage_lab.momentum
python -m stage_lab.policy_audit reference/stage
```

For a single sensor replay add `--block paired --split low --case 0 --mode full` to the score_replay command. The replay checks recorded decisions and feedback. Wall-clock time comes from the original planning calls.

## Collect new trials with frozen checkpoints

These commands use [Isaac Sim and Franka](PANDA.md) with your own assets. Edit the launcher path. Pick an unused output tree. The reference host used an RTX 4090, up to two concurrent Isaac Sim instances, CPU rigid-body physics at 240 Hz and feedback at 7.5 or 15 Hz when enabled. The script below runs serially. Reset variability, rendering load and CPU scheduling can affect outcomes and timings.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/stage-new'
$models = 'reference/stage/learning'
foreach ($block in 'round1','round2','qualify') {
    $stage = @{round1='seed'; round2='round1'; qualify='round2'}[$block]
    foreach ($s in 'low','high') {
        & $sim -B -u stage_franka.py $block --out "$root/$block/$s" --split $s --model "$models/$stage/weights.npz" --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $block/$s" }
    }
}
python -m stage_lab.promotion --root $root --publish
```

To collect the independent comparison alone, define the same three variables and run the following. Each controller receives its own camera data. The optional studio camera records the first full-policy case per family. The offline publisher checks a fresh result directory before writing scores.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u stage_franka.py paired --out "$root/paired/$s" --split $s --model "$models/round2/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Main test failed for $s" }
    & $sim -B -u stage_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/round2/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed for $s" }
    python -m tools.stage_video $root $s
}
python -m stage_lab.score $root --publish
python -m stage_lab.score_replay $root --publish
python -m stage_lab.score_rollout $root --publish
python -m stage_lab.score_report $root
python -m stage_lab.score_figure $root
```

Use `--publish` once per new report. For a separate single-controller run the paired launcher accepts `--champion`. This reads the **reference** promotion file. The full study explicitly runs both controllers, independent of promotion. See [film selection](STAGE_VIDEO.md) for paired re-rendering and the FFmpeg requirements.

## Retrain with your own experience

Use a separate checkout with the older archives through V72 and an empty `reference/stage`. The model and audit paths assume that location. Use new test layouts if you tune the policy after seeing outcomes.

1. Verify the [V71 intervention library](CYCLE_BRANCH.md) with `python -m cycle_lab.library`. The policy uses 56 existing intervention pairs and earlier executions.
2. Run `python -m stage_lab.windows --publish` followed by `python -m stage_lab.fit --publish`. These steps train on historical windows and save the joint V74 model before exploration starts.
3. Run `python -m stage_lab.train --stage seed --publish`. Set `$root = 'reference/stage'` and execute the capture loop one block at a time. After acquiring round one, train with `--stage round1 --publish`. Repeat for round two. Each round writes the candidate and records whether it was retained. Use the retained weights for the next block.
4. Run the two training diagnostics with `--audit --publish` and `--control --publish`. Collect qualification with the frozen weights and publish the acquisition and promotion audits. Run the paired and ablation blocks after the promotion decision. Add `--publish` once to each of the access, approach, momentum and policy diagnostics after the scores are ready.
5. For video generation and website export, see [films](STAGE_VIDEO.md) and [website](WEBSITE.md#v76-evidence).

[Architecture](STAGE_CONTROL.md) · [World model](STAGE_WORLD.md) · [Replay checks](STAGE_RESULTS.md)
