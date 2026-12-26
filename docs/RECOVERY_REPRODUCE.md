# Reproduce the V85–V88 Franka study

[Results](RECOVERY_RESULTS.md) · [Control and qualification](RECOVERY_CONTROL.md) · [Rotation](RECOVERY_WORLD.md) · [Learning](RECOVERY_LEARNING.md) · [Films](RECOVERY_VIDEO.md)

## Explore a decision

Open the [layout viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/recovery.html#atlas88). Color by V85 risk estimate, then select a square. Review the second-push risk and the measured neighbor motion. **Safety changed push 2** compares the score on identical verified candidates with the safety term removed. The separate physical ablation also changes proposal generation. The branch replay uses 13 older V84 training failures and supports restarts before either the third or fourth push.

## Recount 276 executions offline

Download the [review ZIP](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v88-review.zip). Python 3.10 or later suffices. Use a new filename for the CSV. Extract the ZIP to open `inspect.html` locally.

```sh
python v88-review.zip
python v88-review.zip --csv pairs.csv
```

The ZIP recounts the primary and ablation trials, timing, predictions and fixed-candidate comparisons. It excludes raw RGB-D traces, physics checkpoints, the 24 qualification runs, the 26 training branches and the separate retry diagnostic.

## Audit a full checkout

Use the [analysis environment and native verifier](../CONTRIBUTING.md). Run from the repository root. GPU replay is needed to match the recorded CUDA search flags. The reference platform used one RTX 4090, CPU rigid-body simulation, six renders per capture and 240 Hz physics. Arm motion, sensor capture and servo feedback lie outside the planner timer.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_recovery*.py'
python -m recovery_lab.safety
python -m recovery_lab.impact
python -m recovery_lab.impact --test
python -m recovery_lab.windows
python -m recovery_lab.fit
python -m recovery_lab.momentum --historical
python -m recovery_lab.branch_score reference/recovery/branches
python -m recovery_lab.train
python -m recovery_lab.promotion --gate
python -m recovery_lab.score reference/recovery
python -m recovery_lab.score_replay reference/recovery
python -m recovery_lab.score_rollout reference/recovery
python -m recovery_lab.score_report reference/recovery
python -m recovery_lab.momentum
python -m recovery_lab.policy_audit reference/recovery
python -m recovery_lab.promotion
python -m recovery_lab.retry
python -m recovery_lab.resume
```

For one RGB-D replay, append `--block paired --split low --case 0 --mode full` to the score_replay command. To rebuild the weights, use a separate checkout with the historical archives through V84 and an empty `reference/recovery`. Add `--publish` once to the safety and offline impact fits and the [rotation training commands](RECOVERY_WORLD.md). Follow the [branch capture and return updates](RECOVERY_LEARNING.md) before starting the control experiment.

## Collect new trials

Use your local [Isaac Sim and Franka installation](PANDA.md). Set the launcher and choose an unused output directory. In a fresh reproduction checkout, use `reference/recovery` for the canonical website and deployment paths. Repeating the same resets checks reproducibility. New generalization experiments should change the test seeds and use an independent qualification protocol.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/recovery-new'
$weights = 'reference/recovery/learning/weights.npz'
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in 'low','high','west','east') {
        $options = @()
        if ($block -eq 'paired') { $options += '--studio' }
        & $sim -B -u recovery_franka.py $block --out "$root/$block/$s" --split $s --model $weights --renders 6 @options
        if ($LASTEXITCODE) { throw "Capture failed for $block $s" }
    }
}
python -m recovery_lab.promotion --root $root --gate --publish
python -m recovery_lab.score $root --publish
python -m recovery_lab.score_replay $root --publish
python -m recovery_lab.score_rollout $root --publish
python -m recovery_lab.score_report $root
python -m recovery_lab.score_figure $root
python -m recovery_lab.promotion --root $root --publish
foreach ($s in 'low','high','west','east') {
    & $sim -B -u recovery_retry.py --out "$root/retry/$s" --split $s --model reference/bound/travel/bound.npz --renders 6
    if ($LASTEXITCODE) { throw "Recovery test failed for $s" }
}
python -m recovery_lab.retry --root $root --publish
# In a canonical checkout after collecting all pairs
python -m recovery_lab.impact --test --publish
# Continue all issued retries in the canonical checkout.
# West had no eligible stop. On new captures include only families with issued commands.
foreach ($s in 'low','high','east') {
    & $sim -B -u recovery_resume.py --out "reference/recovery/resume/$s" --split $s --model $weights --renders 6
    if ($LASTEXITCODE) { throw "Closed-loop continuation failed for $s" }
}
python -m recovery_lab.resume --publish
```

The retry experiment checks the frozen V81 travel model and loads the V88 planner. The [separate continuation](../recovery_lab/resume.py) uses the original captured RGB-D at each stop to choose the first retry. It switches on the V88 feedback policy from that push onwards. Only the canonical checkout supports this second replay. The deployment smoke test uses the canonical checkout and runs one development layout under the automatically selected controller. It does not enter the reported success or timing statistics.

```powershell
python recovery_deploy.py --sim $sim --split low --out runs/recovery-selected
```

For the six camera recordings and the interactive site, see [film generation](RECOVERY_VIDEO.md) and [site maintenance](WEBSITE.md#v88-evidence).
