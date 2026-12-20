# V65–V68 · Reproduce the Franka study

[Benchmark](FORK_RESULTS.md) · [Physical branches](FORK_BRANCH.md) · [Angular model](FORK_ROTATION.md) · [Learning](FORK_LEARNING.md) · [Controller](FORK_CONTROL.md) · [Films](FORK_VIDEO.md)

## Start with one question

Does a fourth push that looks promising leave the robot a fifth push it can execute? In the [interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/#fork), choose **Fourth-push branches**. The white trace shows measured motion up to that step. The cyan trace shows the predicted target path for a feasible candidate from the preceding observation. Switching the forecast leaves the physics trace intact. Use **Final positions** to see what the controller actually achieved. The selected forecast for push five uses a new RGB-D observation, so it can differ from the previous plan.

For actual alternate executions, go to **Two attempts from one saved state**. Each of the 13 rows compares two newly collected continuations from the V64 failure archive. These development pairs are separate from the 108 V68 test pairs.

## Recount the study with standard Python

Download the [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v68-review.zip). From the same folder run these commands with Python 3.10 or newer. Give the CSV a new filename.

```sh
python v68-review.zip
python v68-review.zip --csv pairs.csv
```

Extract the ZIP to open `inspect.html`. It works offline. The checker recomputes counts and planner timing from saved scores for 216 main executions and 60 ablation runs. A full checkout is needed for the underlying physics traces and camera replay.

## Audit all steps in a checkout

Use the [analysis environment and C++17 verifier](../CONTRIBUTING.md). Work in the repository root. The training commands rebuild models and compare them with published checkpoints. The validation commands never fit on V68 test data. Set the two thread variables before launching Python.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_fork*.py'
python -m fork_lab.branch_score reference/fork/branches
python -m fork_lab.rotation
python -m fork_lab.train --stage seed
python -m fork_lab.train --stage round1
python -m fork_lab.train --stage round2
python -m fork_lab.train --audit
python -m fork_lab.distillation
python -m fork_lab.acquisition
python -m fork_lab.promotion
python -m fork_lab.score reference/fork
python -m fork_lab.score_report reference/fork
python -m fork_lab.score_replay reference/fork
python -m fork_lab.score_rollout reference/fork
python -m fork_lab.alternatives reference/fork
python -m fork_lab.policy_audit reference/fork
```

For a single sensor replay add `--block paired --split low --case 0 --mode full` to the score_replay command. The replay checks recorded decisions and feedback. Wall-clock time comes from the original planning calls.

## Collect new trials with frozen checkpoints

These commands use [Isaac Sim and Franka](PANDA.md) with your own assets. Edit the launcher path. Pick an unused output tree. The reference host used an RTX 4090, up to two concurrent Isaac Sim instances, CPU rigid-body physics at 240 Hz and feedback at 7.5 or 15 Hz when enabled. The script below runs serially. Reset variability, rendering load and CPU scheduling can affect outcomes and timings.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/fork-new'
$models = 'reference/fork/learning'
foreach ($block in 'round1','round2','qualify') {
    $stage = @{round1='seed'; round2='round1'; qualify='round2'}[$block]
    foreach ($s in 'low','high') {
        & $sim -B -u fork_franka.py $block --out "$root/$block/$s" --split $s --model "$models/$stage/weights.npz" --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $block/$s" }
    }
}
python -m fork_lab.promotion --root $root --publish
```

To collect the independent comparison alone, define the same three variables and run the following. Each controller receives its own camera data. The optional studio camera records the first full-policy case per family. The offline publisher checks a fresh result directory before writing scores.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u fork_franka.py paired --out "$root/paired/$s" --split $s --model "$models/round2/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Main test failed for $s" }
    & $sim -B -u fork_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/round2/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed for $s" }
    python -m tools.fork_video $root $s
}
python -m fork_lab.score $root --publish
python -m fork_lab.score_replay $root --publish
python -m fork_lab.score_rollout $root --publish
python -m fork_lab.alternatives $root --publish
python -m fork_lab.score_report $root
python -m fork_lab.score_figure $root
```

Use `--publish` once per new report. For a separate single-controller run the paired launcher accepts `--champion`. This reads the **reference** promotion file. The full study explicitly runs both controllers, independent of promotion. See [film selection](FORK_VIDEO.md) for paired re-rendering and the FFmpeg requirements.

## Retrain with your own experience

Preserve the published checkout for comparisons. Start a separate worktree with the historical inputs through V64 and a fresh `reference/fork` output tree. The training code uses this fixed location. Collect [V65 physical branches](FORK_BRANCH.md) into its `branches` directory and publish the branch audit there. Run `python -m fork_lab.rotation --publish` and `python -m fork_lab.train --stage seed --publish`. Collect just round one from that seed. Train with `--stage round1 --publish`, then collect round two from the retained update, then train with `--stage round2 --publish`. Run qualification and promotion before opening the test data. For new methods informed by these published outcomes reserve a new held-out schedule.
