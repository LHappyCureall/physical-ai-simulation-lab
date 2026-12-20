# Reproduce V53–V56

[Study](TERMINAL_RESULTS.md) · [Policy selection](TERMINAL_LEARNING.md) · [Contact classifier](TERMINAL_ONSET.md) · [Exploration](TERMINAL_EXPLORE.md) · [Films](TERMINAL_VIDEO.md)

## Inspect the results in under a minute

[Download v56-review.zip](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v56-review.zip) and run these commands from your downloads folder with Python 3.10 or later.

```sh
python v56-review.zip
python v56-review.zip --csv pairs.csv
```

The ZIP contains the audited score tables and a standard-library checker. It reconstructs joint passes, neighbor breaches, fourth-to-fifth transitions, paired differences and timing percentiles. It checks coverage against the saved replay totals. The output CSV must be a new file. Extract the ZIP to open `inspect.html` locally. On Low 013 compare the fifth push. On High 012 check what the fourth push did to the approach.

The [online viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#terminal) shows measured XY and yaw after each completed push, with a shared scale for both controllers. Lines join checkpoints. Peak drift includes all intermediate physics ticks. When one policy has already stopped, its last observation remains visible. Timings in both viewers are recorded data from the original host.

## Check the full archive

Use the [analysis dependencies and C++17 compiler](../CONTRIBUTING.md) in a full checkout. Run from the repository root with one BLAS thread. All commands in this section run outside Isaac Sim.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_terminal*.py'
python -m terminal_lab.onset_train
python -m terminal_lab.onset_train --assessment
python -m terminal_lab.explore_replay reference/terminal
python -m terminal_lab.train
python -m terminal_lab.promotion
python -m terminal_lab.score reference/terminal
python -m terminal_lab.score_replay reference/terminal
python -m terminal_lab.score_report reference/terminal
python -m terminal_lab.contribution reference/terminal
python -m terminal_lab.transfer reference/terminal
```

The training commands refit the saved models. The exploration replay checks two online learners, each continued through two rounds and frozen for validation. The qualification step reads the eight development pairs only. The main replay re-registers the cameras and checks each decision and servo request against its log. The contribution analysis removes individual ranking terms on the recorded candidate sets. The last command separately checks the crossed friction captures. To inspect one execution first, run the following command.

```sh
python -m terminal_lab.score_replay reference/terminal --block paired --split low --case 13 --mode full
```

## Run the simulator

Use the [Franka setup](PANDA.md) and your own locally licensed simulator assets. Adjust the launcher. The original run used Isaac Sim 6.2.0-rc.14, PhysX CPU dynamics at 240 Hz, an RTX camera and two concurrent processes on one host. The example runs sequentially. Rendering and physics can vary between runs. Search timing excludes model loading, warm-up, sensing, visual registration and arm execution.

For fresh adaptation data follow the [collection commands](TERMINAL_EXPLORE.md) and use `python -m terminal_lab.train --root runs/terminal-new --publish`. The comparison below pins the **archived** deployment weights to keep the model hashes comparable. Fresh response weights are a separate experiment. The default capture and scorer both verify checkpoint identity.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v56-new'
$model = 'reference/terminal/learning/weights.npz'
foreach ($s in 'low','high') {
    & $sim -B -u terminal_franka.py --out "$root/qualify/$s" --model $model --split $s --renders 6 --qualify
    if ($LASTEXITCODE -ne 0) { throw "Qualification failed in $s" }
}
python -c "from pathlib import Path; from terminal_lab.promotion import qualify; print(qualify(Path('runs/v56-new'),publish=True))"
foreach ($s in 'low','high') {
    & $sim -B -u terminal_franka.py --out "$root/paired/$s" --model $model --split $s --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Pair capture failed in $s" }
    & $sim -B -u terminal_franka.py --out "$root/ablate/$s" --model $model --split $s --renders 6 --ablate
    if ($LASTEXITCODE -ne 0) { throw "Component study failed in $s" }
    & $sim -B -u terminal_transfer.py --out "$root/swap/$s" --model $model --split $s --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Friction swap failed in $s" }
    python -m tools.terminal_video $root $s
}
python -m terminal_lab.score $root --publish
python -m terminal_lab.score_replay $root --publish
python -m terminal_lab.score_figure $root
python -m terminal_lab.score_report $root
python -m terminal_lab.contribution $root --publish
python -m terminal_lab.transfer $root --publish
```

Each output directory must be new. The analysis flag `--publish` writes results locally. The main study includes 216 matched executions plus 40 in the separate ablations. The 16 qualification runs and the 32 supplementary friction runs are excluded. A quick deployment check using the installed qualification record takes just one trial.

```powershell
& $sim -B -u terminal_franka.py --champion --out runs/v56-champion --model $model --split low --renders 6 --count 1
```

## Rebuild the site

See the [video procedure](TERMINAL_VIDEO.md) for the side-by-side renders. The [site exporter](../tools/terminal_site.py) uses the checked archive at `reference/terminal`. With the transient studio frames still available, `python -m tools.terminal_site --studio` makes the raw camera clips. The repository retains the encoded films and original RGB-D sensor data. Rebuilding the annotated and raw side-camera videos from scratch requires a new studio capture. Run `python -m tools.terminal_site` to rebuild the review ZIP, measured layout tables and comparison films for the [static site](WEBSITE.md).
