# V144 · Braking and recovery with Franka

[Paired results](BRAKE_RESULTS.md) · [Interactive replay](https://lhappycureall.github.io/physical-ai-simulation-lab/brake.html) · [Film production](BRAKE_VIDEO.md) · [Offline review](../examples/v144-review.zip)

## Two control rates

At each planning boundary we use the registered object poses, the command history, estimates of friction and mass, and measured paddle impulses. [V140](PHASE_CONTROL.md) supplies adaptive depth, multi-material verification, feasibility vetoes, visual descent checks and the guide trajectory. V144 changes three parts of this system.

1. The [V142 recurrent model](BRAKE_SPIN.md) learns the direction and timing of angular reversals. We price the projected angular risk at the first step. We test later steps separately by forecasting the actual commands without observing later images.
2. The [V143 distributional critic](BRAKE_POLICY.md) estimates the lower tail of the return. Its bounded adjustment replaces the V138 return price. Training uses the outcomes of [60 physical continuations](BRAKE_BRANCHES.md) of historical failures. The optimizer does not update from the V144 trials.
3. During push and lift the [V141 monitor](BRAKE_STOP.md) forecasts displacement from recent RGB-D samples. The small longitudinal controller replans the trim on a warning, holding the largest request through lift. Motion still follows the rate-limited servo and the original stroke clock. The arm parks and measures all bodies again before the next full search.

A latched brake signals recovery to the next MPC call. For each verified first action, let $p$ be its estimated breach probability and $m$ its predicted maximum neighbor displacement in millimeters. Recovery adds the following cost in mm to the existing risk and return terms.

$$
\min(18,0.85\max(0,m-12)+40p)
$$

[The planner](../brake_lab/planner.py) reranks the feasible sequences, keeps every veto and executes the selected first action after visual clearance. It may stop if there is no acceptable action. A change in top proposal can be undone by the approach check. Recovery receives no extra pushes. At the fifth push, a brake cannot invoke another search. This implementation does not run a full GPU search mid-stroke.

The simulator provides ground truth for training targets and evaluation. The live policy receives calibrated RGB-D input from overhead and an oblique view when requested. It assumes colored tabletop pieces, a registered camera setup and a shape scan. The tests concern new layouts and new combinations of known shapes in Isaac Sim 6.2. They do not establish transfer to other sensors or a physical robot.

## Fixed panels

The [generator](../brake_lab/robot.py) checks starts against previous releases. The [freeze record](../reference/brake/freeze.json) covers 136 source files, 35 model inputs and six training records. A V140 development start was used for the smoke test. The 12 qualification starts, 108 primary starts and 12 ablation starts are separate.

| Family | Target and two neighbor IDs | Nominal target friction | Lane angle, radians | Paired seed |
|---|---|---:|---:|---:|
| Low | 107, 2, 9 | 0.269 | 0 | 144062 |
| High | 104, 54, 4 | 0.455 | 0 | 144063 |
| West | 111, 10, 2 | 0.343 | −0.10 | 144064 |
| East | 105, 4, 11 | 0.392 | +0.10 | 144065 |

There are 27 independent paired layouts per family. Qualification uses prior shape sets. V140 runs before V144 in each pair. Both policies replan the same probe. It is executed once and the simulator restores the measured post-probe state for each continuation, including the visual history and arm drive. Contact solver caches can differ after reset. A pass requires final target error at most 10 mm and neither neighbor displaced more than 20 mm from reset on any 240 Hz tick. Five pushes include the probe.

| Control | Change |
|---|---|
| `nobrake` | Keep recording warnings but withhold the V141 intervention and its recovery signal |
| `norl` | Restore V138 return pricing |
| `nospin` | Restore V139 angular prediction |
| `norecover` | Keep V141 braking but withhold the extra charge at the next planner call |
| `full` | All components enabled |

The controls use three additional layouts per family. Timing includes approach decisions, kinematics and stop decisions. It excludes rendering, pose registration, servo updates and motion. Host load and fixed execution order can affect timing. The controls still compute diagnostic forecasts, so their timings do not isolate each model's cost.

## Promotion

The [frozen criteria](../brake_lab/criteria.py) require retention checks, six or more qualification passes while matching or beating V140, strictly more primary passes than V140 with at least 82/108, no extra breaches and P95 below 80 ms on both panels. At least 30 complete four-push cases must have a mean rotation error with a 95% upper bound below 10°. On qualification, V144 passed eight versus nine for V140 and each had one breach. This alone blocks promotion. The [launch check](../brake_lab/promotion.py) keeps V46 if any check fails or evidence is missing. Scoring still proceeds on all planned layouts.

## Verify the release

Read [the offline recount](BRAKE_RESULTS.md#recount-the-trials) for a standard-library option. Full verification needs the [analysis environment](../CONTRIBUTING.md), CUDA and the native verifier. The default comparison commands leave the records intact.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'reference/brake'
python -B -m unittest discover -s tests -p 'test_brake*.py'
python -B -m brake_lab.stop_fit
python -B -m brake_lab.spin_windows
python -B -m brake_lab.spin_fit
python -B -m brake_lab.branches
python -B -m brake_lab.utility_fit
python -B -m brake_lab.freeze
python -B -m brake_lab.promotion --gate
python -B -m brake_lab.score $root
python -B -m brake_lab.score_replay $root --workers 1
python -B -m brake_lab.spin_rollout $root
python -B -m brake_lab.spin_audit --root $root
python -B -m brake_lab.score_report $root
python -B -m brake_lab.promotion
python -B -m tools.brake_replay_video $root --verify
```

## Rerun in Isaac Sim

Adjust the simulator path for your machine. Keep the original training inputs and choose an unused destination for physical output. For a quick run, append `--count 1` to a single paired launch, then inspect it with `python -B -m brake_lab.score runs/new144/paired/low --block paired --split low --partial`. Full commands follow.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new144'
if (Test-Path -LiteralPath $dest) { throw 'Choose a fresh output directory' }
python -B -m brake_lab.freeze
if ($LASTEXITCODE) { throw 'Changed inputs' }
foreach ($block in 'gate','paired','ablate') {
    $extra = @()
    if ($block -eq 'paired') { $extra = @('--studio') }
    foreach ($family in 'low','high','west','east') {
        $out = "$dest/$block/$family"
        & $sim -B -u brake_franka.py $block --out $out --split $family --model $model --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$out/complete.txt" -Raw).Trim() -ne 'OK') { throw "Check $out" }
    }
    if ($block -eq 'gate') {
        python -B -m brake_lab.promotion --root $dest --gate --publish
        if ($LASTEXITCODE) { throw 'Incomplete qualification' }
    }
}
python -B -m brake_lab.score $dest --publish
python -B -m brake_lab.score_replay $dest --workers 1 --publish
python -B -m brake_lab.spin_rollout $dest --publish
python -B -m brake_lab.spin_audit --root $dest --publish
python -B -m brake_lab.score_report $dest
```

Use `python -B brake_deploy.py --sim $sim --split low --out runs/selected144` for a separate launch of the published default on one qualification layout. The deployment test is excluded from the main panel.
