# Reproducing V61–V64

[First contact](CLEARANCE_PROBE.md) · [Physical branches](CLEARANCE_BRANCH.md) · [Learning](CLEARANCE_LEARNING.md) · [Controller](CLEARANCE_CONTROL.md) · [Benchmark](CLEARANCE_RESULTS.md) · [Rollback diagnostic](CLEARANCE_SHADOW.md) · [Video](CLEARANCE_VIDEO.md)

## Check the study without Isaac Sim

Download [v64-review.zip](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v64-review.zip). In the same folder use Python 3.10+ with its standard library.

```sh
python v64-review.zip
python v64-review.zip --csv pairs.csv
```

Choose an unused CSV filename. The checker recounts 216 primary executions and 60 component runs, including clearance interventions, contact events, terminal outcomes and recorded timing. Extract the archive to open `inspect.html`. The additional 12 runs of a rejected network are a separate [diagnostic](CLEARANCE_SHADOW.md).

The [website](https://lhappycureall.github.io/physical-ai-simulation-lab/#clearance) compares the controllers on all 108 layouts. Select **Revised probe** to see an original and a revised clearance. The two gap values come from the same initial V64 RGB-D registration. The early-contact labels come from each controller's own contact trace. Slide to the last stroke to see the number of feasible plans and estimated probability of eventual joint success. This probability is conditional on the model and the actions it learned from. The pass label comes from the physical trace.

## Rebuild the evidence in a full checkout

Install the [analysis environment and C++17 compiler](../CONTRIBUTING.md) and work from the repository root. Keep the archived study intact. These commands read the saved data. The training stages repeat optimization and compare it with the saved checkpoints. The sensor replay re-executes the controller using recorded camera data and hand impulses.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_clearance*.py'
python -m clearance_lab.branch_score reference/clearance/branches
python -m clearance_lab.train --stage seed
python -m clearance_lab.train --stage round1
python -m clearance_lab.train --stage round2
python -m clearance_lab.train --audit
python -m clearance_lab.acquisition
python -m clearance_lab.promotion
python -m clearance_lab.score reference/clearance
python -m clearance_lab.score_replay reference/clearance
python -m clearance_lab.score_report reference/clearance
python -m clearance_lab.score_shadow reference/clearance
python -m clearance_lab.shadow_score reference/clearance
python -m clearance_lab.probe_audit reference/clearance
python -m clearance_lab.opportunity reference/clearance
python -m clearance_lab.crossover reference/clearance
python -m clearance_lab.stress_audit reference/clearance/stress
```

For a single camera replay use `python -m clearance_lab.score_replay reference/clearance --block paired --split low --case 0 --mode full`. The [entry point](../clearance_franka.py) also accepts `--champion` for a separate single-policy paired-block run. It uses the saved qualification decision. Leave it off to run the two-policy study.

## Collect new data on Franka in Isaac Sim

Use the [Franka setup](PANDA.md) with your own simulator and assets. Adjust the launcher. The recorded runs used CPU rigid-body dynamics at 240 Hz, an RTX 4090 and up to two concurrent simulation processes. The commands below run sequentially. Hardware, rendering load, solver state and thread scheduling can affect the measurements.

The [V63 instructions](CLEARANCE_BRANCH.md) cover restoring 16 failed histories and executing both continuations. The following commands reproduce the V63 acquisition and qualification schedule with the **archived incoming checkpoint at each stage**. A new run leaves the archived training set unchanged. Use a fresh output root. Each capture refuses to overwrite a directory.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v64-new'
$models = 'reference/clearance/learning'
foreach ($block in 'round1','round2','qualify') {
    $stage = @{round1='seed'; round2='round1'; qualify='round2'}[$block]
    foreach ($s in 'low','high') {
        & $sim -B -u clearance_franka.py $block --out "$root/$block/$s" --split $s --model "$models/$stage/weights.npz" --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Capture failed for $block/$s" }
    }
}
python -m clearance_lab.promotion --root $root --publish
```

To reproduce the V64 comparison alone, define the same three variables, then run the next block. Each family has 27 paired layouts and three independent ablation layouts. `--studio` saves the side camera on the first challenger layout. Both policies still get their own RGB-D feedback on every layout.

```powershell
foreach ($s in 'low','high','west','east') {
    & $sim -B -u clearance_franka.py paired --out "$root/paired/$s" --split $s --model "$models/round2/weights.npz" --renders 6 --studio
    if ($LASTEXITCODE -ne 0) { throw "Paired study failed in $s" }
    & $sim -B -u clearance_franka.py ablate --out "$root/ablate/$s" --split $s --model "$models/round2/weights.npz" --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed in $s" }
    python -m tools.clearance_video $root $s
}
python -m clearance_lab.score $root --publish
python -m clearance_lab.score_replay $root --publish
python -m clearance_lab.score_report $root
python -m clearance_lab.score_shadow $root --publish
python -m clearance_lab.opportunity $root --publish
python -m clearance_lab.crossover $root --publish
python -m clearance_lab.score_figure $root
```

Write `--publish` only on the first scoring pass at each fresh destination. FFmpeg with libx264 and Pillow are required for annotated footage. The studio captures are separate from the [recorded-state comparison films](CLEARANCE_VIDEO.md).

## Refit with new experience

Use a separate checkout containing the inputs through V60. Keep the V64 reference study in the original checkout. The learner binds stages to its own `reference/clearance` tree. In the new checkout, use that fresh tree as the collection root. Reproduce the [16 matched branches](CLEARANCE_BRANCH.md) under its `branches` directory.

1. Run `python -m clearance_lab.train --stage seed --publish` to fit the historical critic, policy and terminal score.
2. Collect just `round1` using the seed. Fit `python -m clearance_lab.train --stage round1 --publish`.
3. Collect just `round2` using the retained first-round weights. Fit `python -m clearance_lab.train --stage round2 --publish`. Check each training log before interpreting the weights. The candidate and retained networks can differ.
4. Collect `qualify` and run the promotion check. Audit the learning stages with `python -m clearance_lab.train --audit` and the acquisition with `python -m clearance_lab.acquisition --publish`.
5. Before collecting test cases, freeze the checkpoint and policy selection. When comparing a new method, reserve a fresh test schedule if prior outcomes informed the method.

To reproduce the additional diagnostic using the published round-two candidate, follow the [shadow protocol](CLEARANCE_SHADOW.md). Its controller has no authority to select the active model. The [opening contact stress test](CLEARANCE_STRESS.md) uses the V60 checkpoint and a separate schedule.
