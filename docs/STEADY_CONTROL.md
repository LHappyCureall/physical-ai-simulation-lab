# V156 · When to try a new controller and when to switch back

[Results](STEADY_RESULTS.md) · [Training branches](STEADY_BRANCHES.md) · [Visual model](STEADY_VISION.md) · [Rotation model](STEADY_SPIN.md) · [Films](STEADY_VIDEO.md)

## What the controller learns

We fit [two ensembles](../steady_lab/returns_fit.py), one for each of the second and third pushes. Each observation is a difference between two candidate feature vectors at a verified historical start. The target is the corresponding difference in measured multi-step returns. It includes the entire executed continuation, a cost for each additional push, a terminal goal penalty and a penalty for a neighbor crossing the displacement bound. The [lambda return](../repeat_lab/credit_fit.py) uses discount 0.95, trace coefficient 0.8 and V152 continuation estimates. This is offline value learning. Evaluation does not update the weights.

We resample decisions with replacement 64 times per horizon, preserving both arms, and fit ridge models with penalty 2. Three historical layouts are excluded from both fits. On each current target shortlist we center predicted action values over the available target commands. For mean advantage m and bootstrap spread s we keep only the signed excess of |m| above 1.28s + 0.015. This heuristic discourages unstable changes. The ensemble spread has no guaranteed coverage. A smooth saturation caps the absolute V148 gain adjustment at 0.12. The adjustment ramps from zero at estimated friction 0.30 to full weight at 0.40. Later pushes, single target options and neighbor actions retain their V148 values. See [online value calculation](../steady_lab/returns.py) and [fit diagnostics](../reference/steady/returns/fit.json).

The [planner](../steady_lab/planner.py) also incorporates the V155 probability of a reversal, extreme rotation risk, disagreement in possible turns, observed drift and the previous visual uncertainty. The additional fee is scaled down for low exposure. Existing clearance and collision vetoes remain in force. V154 corrects servo measurements. We keep the V149 descent check. During motion, a bounded fraction of the V151 joint correction reaches the arm, depending on estimated sensor noise. Braking still takes priority. Logged forward and left changes are the scaled increments. The logged gain describes the original optimizer proposal.

## Which data can change the decision?

1. [Historical V153 starts](STEADY_BRANCHES.md) supply the branch learner. All V154 and V155 training and calibration inputs predate the new layouts.
2. [Freeze](../reference/steady/freeze.json) records sources, weights, starting conditions and thresholds before qualification.
3. Six qualification pairs per scene determine **provisional** eligibility. V156 needs at least four passes, no lost V148 passes, no extra neighbor breaches, P95 below 80 ms, and either a new pass or fewer breaches. [Eligibility](../reference/steady/eligibility.json) is written before any independent pair runs.
4. For each of the 108 primary layouts, the [router](../steady_lab/routing.py) selects a policy before the probe. Both policies execute in counterbalanced order from matching starts. Only the selected outcome can trigger a rollback. If the selected V156 trial fails, the next case in that scene uses V148 for the rest of the stream. The failed case stays in the score. The two complete arms remain available as independent comparisons with no substitutions.
5. A separate 12-layout stream starts from the same qualification decisions and executes only the selected controller. The [audit](../steady_lab/route_audit.py) reconstructs both streams, validates the order against the manifests and checks that new probes are distinct.
6. [Permanent promotion](../steady_lab/criteria.py) requires at least 82 out of 108 primary passes and a gain over V148, no extra breaches, both qualification and independent planning P95 below 80 ms, and qualification passes at least as high as V148 and at least 12. At least 30 complete four-step forecasts must have a 95% upper confidence bound below 10° for their mean error. All 24 intervention pairs and 12 same-policy physical repeats must match their respective checks. Each scene also has to qualify, retain the candidate in both streams and match or beat the baseline on its own primary outcomes, breaches and latency budget. The permanent fallback is V46. V148 is the experimental reference within the trial streams.

The rollback signal uses the simulator's terminal score after an episode. A physical robot would need an independently validated task monitor. The controller never receives ground-truth poses during a live push. These are known tabletop shapes in fresh arrangements, viewed by calibrated RGB-D cameras. Sensor corruption is randomized in training and evaluated separately on archived images. The new physical panels use live Isaac Sim cameras under their normal rendering settings.

## Fixed design

The [layout generator](../steady_lab/robot.py) checks starts against earlier experiments. The per-family seeds begin at 156052 for qualification, 156062 for primary pairs, 156072 for ablations and 156082 for single-controller verification. Within each block they increase by one from Low to East.

| Scene | Target, neighbors | Friction | Lane rotation (rad) |
|---|---|---:|---:|
| Low | 105, 10, 2 | 0.270 | 0 |
| High | 107, 54, 9 | 0.454 | 0 |
| West | 111, 11, 4 | 0.343 | −0.10 |
| East | 104, 2, 54 | 0.398 | +0.10 |

Twelve additional layouts rotate eight modes. The full controller and its repeat use the same weights, new resets and fresh camera streams. The other six are the complete V152 controller, V149 servo estimates in place of V154, no joint correction, V148 continuation values, relaxed safeguards on learned changes, and V150 angular predictions. The relaxed mode removes the friction and uncertainty shrinkage, increases the allowed learned value change, restores the unscaled V151 increment and removes the adaptive fee discount. This comparison tests a package of restrictions. The hard vetoes remain enabled.

## Verify the published records

Run from the repository root in the [analysis environment](../CONTRIBUTING.md). Set the local Isaac Sim path as appropriate. The commands compare against existing results. Exact replay loads Isaac Sim's own Python environment to avoid library-dependent choices among nearly identical candidates.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reference/steady'
python -B -m unittest discover -s tests -p 'test_steady*.py'
python -B -m steady_lab.interventions
python -B -m steady_lab.returns_fit
python -B -m steady_lab.freeze
python -B -m steady_lab.routing $root
python -B -m steady_lab.score $root
python -B -m steady_lab.route_audit $root
python -B -m steady_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m steady_lab.sensing $root
python -B -m steady_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& $sim -B -u steady_replay.py $root
python -B -m steady_lab.release $root
```

## Two supplementary checks

We added two diagnostics after freezing the protocol. Neither affects the eligibility, the 108-pair score or the promotion decision.

* [Action credit](../tools/steady_credit.py) counts unblocked candidates, the subset with multiple target options, and those clearing the bootstrap margin before the friction ramp. It checks which final commands actually carry an update. The reranking comparison restores the original V148 continuation fee on the same shortlist, keeping every other term fixed. It compares the initial proposals before the arm descends. It cannot predict what a complete alternative trajectory would have done.
* [Rollback drill](../steady_lab/drill.py) deliberately starts V156 on historical V152 High layouts 001, 006, 008, 022, 002 and 005 in that order. No shadow controller runs. We inject only the initial selection. The terminal result comes from the actual physics trace. Verification independently rebuilds the expected sequence from each measured outcome and checks which controller executed next.

```powershell
python -B -m tools.steady_credit reference/steady
python -B -m steady_lab.drill reference/steady/drill/high
# To collect a separate drill using the installed simulator
& $sim -B -u steady_drill.py --split high --renders 6 --model reference/rescue/learning/weights.npz --out runs/new-drill156
python -B -m steady_lab.drill runs/new-drill156
```

## Collect new physical executions

Use the frozen checkpoint and a new directory. A single short check can instead use `smoke` on Low with `--count 1`. It reuses an earlier layout and never enters official scoring.

```powershell
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new156'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate','deploy') {
    $extra = @()
    if ($block -eq 'paired') {
        python -B -m steady_lab.routing $root --publish
        if ($LASTEXITCODE) { throw 'Qualification failed to run' }
        $extra = @('--studio')
    }
    foreach ($scene in 'low','high','west','east') {
        $dest = "$root/$block/$scene"
        & $sim -B -u steady_franka.py $block --model $model --out $dest --split $scene --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
```

For a fresh capture, run the verification sequence from `steady_lab.score` through `steady_lab.release` with `--publish` appended once per command. This writes only local result files. New rendering, hardware load and floating-point differences can change outcomes and timings.
