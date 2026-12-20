# Reproducing V57–V60

[Failure branches](BUDGET_BRANCH.md) · [Return learning](BUDGET_LEARNING.md) · [Controller audit](BUDGET_CONTROL.md) · [Primary and ablation results](BUDGET_RESULTS.md) · [Camera and replay films](BUDGET_VIDEO.md)

## Check the outcomes with standard Python

Download [v60-review.zip](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v60-review.zip). In the same folder, use Python 3.10 or later.

```sh
python v60-review.zip
python v60-review.zip --csv pairs.csv
```

Use a new CSV filename. The ZIP checks 108 primary layouts with two controllers and eight other layouts with five controllers. It reconstructs pass labels, transitions at pushes three through five, paired outcomes and recorded planning percentiles. It also compares counts with the independent sensor replay. Extract it and open `inspect.html` to explore the trials. The archive contains tables and a checker. Measuring latency on your machine requires running Isaac Sim.

The [online viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#budget) shows the measured positions and yaw after each push. On Low 000, select push four and then the final positions. The V60 error drops from 16.58 to 11.22 mm, just outside the 10 mm radius. High 000 finishes on push four. If either policy stops early, its final pose stays on screen.

## Rebuild the evidence in a full checkout

Install the [analysis environment and C++17 compiler](../CONTRIBUTING.md) and work from the repository root. Keep the archived study intact. These commands read the saved data. The training stages repeat optimization and compare it with the saved checkpoints. The sensor replay re-executes the controller using recorded camera data and hand impulses.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_budget*.py'
python -m budget_lab.branch_score reference/budget/branches
python -m budget_lab.train --stage seed
python -m budget_lab.train --stage round1
python -m budget_lab.train --stage round2
python -m budget_lab.train --audit
python -m budget_lab.acquisition
python -m budget_lab.promotion
python -m budget_lab.score reference/budget
python -m budget_lab.score_replay reference/budget
python -m budget_lab.score_report reference/budget
python -m budget_lab.influence reference/budget
python -m budget_lab.finish reference/budget
python -m budget_lab.probe_audit reference/budget
```

For a single camera replay use `python -m budget_lab.score_replay reference/budget --block paired --split low --case 0 --mode full`. The [entry point](../budget_franka.py) also accepts `--champion` for a separate single-policy paired-block run. It uses the saved qualification decision. Leave it off to run the two-policy study.

## Collect new data on Franka in Isaac Sim

Use the [Franka setup](PANDA.md) with your own simulator and assets. Adjust the launcher. The recorded runs used CPU rigid-body dynamics at 240 Hz, an RTX 4090 and up to two concurrent simulation processes. The commands below run sequentially. Hardware, rendering load, solver state and thread scheduling can affect the measurements.

The [V57 instructions](BUDGET_BRANCH.md) cover restoring 12 failed histories and executing both continuations. The following commands reproduce the V59 acquisition and qualification schedule with the **archived incoming checkpoint at each stage**. A new run leaves the archived training set unchanged. Use a fresh output root. Each capture refuses to overwrite a directory.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v60-new'
$models = 'reference/budget/learning'
foreach ($block in 'round1','round2','qualify') {
    $stage = @{round1='seed'; round2='round1'; qualify='round2'}[$block]
    foreach ($s in 'low','high') {
        & $sim -B -u budget_franka.py $block --out "$root/$block/$s" --split $s --model "$models/$stage/weights.npz" --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $block/$s" }
    }
}
python -m budget_lab.promotion --root $root --publish
```

To reproduce the V60 comparison alone, define the same three variables, then run the next block. Each family has 27 paired layouts and two independent ablation layouts. `--studio` saves the side camera on the first challenger layout. Both policies still get their own RGB-D feedback on every layout.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u budget_franka.py paired --out "$root/paired/$s" --split $s --model "$models/round2/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Paired study failed in $s" }
    & $sim -B -u budget_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/round2/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed in $s" }
    python -m tools.budget_video $root $s
}
python -m budget_lab.score $root --publish
python -m budget_lab.score_replay $root --publish
python -m budget_lab.score_report $root
python -m budget_lab.influence $root --publish
python -m budget_lab.finish $root --publish
python -m budget_lab.score_figure $root
```

The video step uses FFmpeg with libx264 and Pillow. The state replays have a separate [rendering procedure](BUDGET_VIDEO.md). For a new learning cycle use a separate checkout with fresh V57 and V59 output paths under `reference/budget`. Retain the preceding versions' inputs. Run `python -m budget_lab.train --stage seed --publish` after branch scoring, then `--stage round1 --publish` after the first collection and `--stage round2 --publish` after the second. Use those weights for subsequent captures in that checkout. Run the training audit, acquisition audit and promotion with `--publish` once after qualification. New weights and timings belong to the new run. Preserve its full logs to interpret any differences.
