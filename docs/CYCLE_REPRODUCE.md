# V69–V72 · Reproduce the Franka study

[Benchmark](CYCLE_RESULTS.md) · [Physical branches](CYCLE_BRANCH.md) · [Contact model](CYCLE_WORLD.md) · [Learning](CYCLE_LEARNING.md) · [Controller](CYCLE_CONTROL.md) · [Films](CYCLE_VIDEO.md)

## Start with one question

Can a single post-probe estimate predict the state after four pushes? In the [interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/#cycle), choose **Four-step forecasts**. Read the row of 3D rotation errors for V72, compare with the frozen guide and step through the measured poses above it. A blank step means the arm stopped early. The four-step metric is conditional on issuing four more commands. The top view shows plans recomputed from each new observation, so it can disagree with the open-loop errors.

For actual interventions, scroll to **Two attempts from one saved state**. Each of the 16 rows compares two real simulated continuations of a V68 failure. These development pairs are disjoint from the 108 V72 test pairs.

## Recount the study with standard Python

Download the [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v72-review.zip). From the same folder run these commands with Python 3.10 or newer. Give the CSV a new filename.

```sh
python v72-review.zip
python v72-review.zip --csv pairs.csv
```

Extract the ZIP to open `inspect.html`. It works offline. The checker recomputes counts, planner times and rotation statistics from individual entries for 216 main executions and 60 ablation runs. A full checkout is needed for the underlying physics traces and camera replay.

## Audit all steps in a checkout

Use the [analysis environment and C++17 verifier](../CONTRIBUTING.md). Work in the repository root. The reference environment used PyTorch 2.11.0 with CUDA 12.8. The joint model and its gradient tests use CPU double precision. Full decision replay needs CUDA to reproduce the recorded GPU flags. The optional CPU screening path supports local development. FFmpeg encodes the videos. The training commands rebuild models and compare them with published checkpoints. The validation commands never fit on V72 test data. Set the two thread variables before launching Python.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_cycle*.py'
python -m cycle_lab.branch_score reference/cycle/branches
python -m cycle_lab.library
python -m cycle_lab.windows
python -m cycle_lab.fit
python -m cycle_lab.footprint
python -m cycle_lab.train --stage seed
python -m cycle_lab.train --stage round1
python -m cycle_lab.train --stage round2
python -m cycle_lab.train --audit
python -m cycle_lab.train --control
python -m cycle_lab.acquisition
python -m cycle_lab.screen_check
python -m cycle_lab.promotion
python -m cycle_lab.score reference/cycle
python -m cycle_lab.score_report reference/cycle
python -m cycle_lab.score_replay reference/cycle
python -m cycle_lab.score_rollout reference/cycle
python -m cycle_lab.finish
python -m cycle_lab.late
python -m cycle_lab.footprint_eval
python -m cycle_lab.policy_audit reference/cycle
```

For a single sensor replay add `--block paired --split low --case 0 --mode full` to the score_replay command. The replay checks recorded decisions and feedback. Wall-clock time comes from the original planning calls.

## Collect new trials with frozen checkpoints

These commands use [Isaac Sim and Franka](PANDA.md) with your own assets. Edit the launcher path. Pick an unused output tree. The reference host used an RTX 4090, up to two concurrent Isaac Sim instances, CPU rigid-body physics at 240 Hz and feedback at 7.5 or 15 Hz when enabled. The script below runs serially. Reset variability, rendering load and CPU scheduling can affect outcomes and timings.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/cycle-new'
$models = 'reference/cycle/learning'
foreach ($block in 'round1','round2','qualify') {
    $stage = @{round1='seed'; round2='round1'; qualify='round2'}[$block]
    foreach ($s in 'low','high') {
        & $sim -B -u cycle_franka.py $block --out "$root/$block/$s" --split $s --model "$models/$stage/weights.npz" --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $block/$s" }
    }
}
python -m cycle_lab.promotion --root $root --publish
```

To collect the independent comparison alone, define the same three variables and run the following. Each controller receives its own camera data. The optional studio camera records the first full-policy case per family. The offline publisher checks a fresh result directory before writing scores.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u cycle_franka.py paired --out "$root/paired/$s" --split $s --model "$models/round2/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Main test failed for $s" }
    & $sim -B -u cycle_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/round2/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed for $s" }
    python -m tools.cycle_video $root $s
}
python -m cycle_lab.score $root --publish
python -m cycle_lab.score_replay $root --publish
python -m cycle_lab.score_rollout $root --publish
python -m cycle_lab.footprint_eval --root $root --publish
python -m cycle_lab.score_report $root
python -m cycle_lab.score_figure $root
```

Use `--publish` once per new report. For a separate single-controller run the paired launcher accepts `--champion`. This reads the **reference** promotion file. The full study explicitly runs both controllers, independent of promotion. See [film selection](CYCLE_VIDEO.md) for paired re-rendering and the FFmpeg requirements.

## Retrain with your own experience

Keep the original evidence intact. In a separate development checkout, start with the V68 archives and a fresh `reference/cycle` directory. The training paths are fixed to this location. Use the acquisition instructions in [V71 branches](CYCLE_BRANCH.md) and point the branch root to `reference/cycle/branches`. After the two-arm audit, use the sequence below.

1. Run `python -m cycle_lab.library --publish` to transfer the verified physical actions.
2. Publish `cycle_lab.windows`, then `cycle_lab.fit` and optionally `cycle_lab.footprint` with the same `python -m … --publish` pattern. Only the first two are required by the online controller.
3. Train `python -m cycle_lab.train --stage seed --publish`. Collect only round one from that seed, with `$root = 'reference/cycle'`. Run the same training command with `--stage round1`. Repeat for round two, using the retained weights. Each round writes both the candidate and the retention decision.
4. Record qualification, publish the promotion decision, then run the independent benchmark. Use a fresh schedule for any controller tuned after viewing these outcomes.

[Architecture](CYCLE_CONTROL.md) · [World model](CYCLE_WORLD.md) · [Replay checks](CYCLE_RESULTS.md)
