# V164 · Can repeated physical trials improve closed-loop control?

[Results](EVIDENCE_RESULTS.md) · [Training forks](EVIDENCE_BRANCHES.md) · [Safety and policy updates](EVIDENCE_RETURNS.md) · [Event model](EVIDENCE_SPIN.md) · [Films](EVIDENCE_VIDEO.md)

## Which signal can change a command?

The [planner](../evidence_lab/planner.py) screens candidates on CUDA, applies geometry, tipping and displacement checks, and prices the third-push target contacts using V162. The policy consumes a friction estimate from the probe. A restricted candidate cannot earn a positive bonus. The final approach can still force a retreat or a different contact. Each decision log preserves the proposal, the actual selection and every charge. The continuous controls are simulated Panda actions under RGB-D feedback.

V163 uses the selected candidate's pre-contact risk of a large turn or orientation error to request closer observation. We retain every scheduled image and insert midpoint frames at 30 or 60 Hz where the left sample falls between 30% of the push and 80 ms into lift. These frames pass through the same recursive filter and can change the actual servo commands. A separate offline forecast experiment restarts the predicted trajectory from at most one later observation. Only open-loop forecasts count toward the four-step goal.

## How policies compete

The base V148 brake and steering stay active. At every camera tick, three feedback modes compete for control of an optional two-axis correction. Guard disables that correction on a prior brake, invisible body, prior peak drift of 10 mm, high exposure, uncertainty above 0.65 mm, a severe-turn probability of at least 0.35 or predicted contact risk of at least 0.5. Damped scales it by 0.4 for moderate risk, including contact risk of at least 0.2. Joint uses the ordinary uncertainty-scaled correction. The contact term is available for third-push target decisions with at least two target proposals.

The [router](../evidence_lab/routing.py) compares full V164 to V148 in six qualification pairs per scene. A retained policy needs at least four passes, no lost passes or additional violations, a better success or violation count and planning P95 below 80 ms. It returns control to V148 after any failure on a selected trial. Both arms always run on the 108 primary layouts. We record the prospective choice separately and also run a fresh set of 12 layouts with only that choice. We never tune weights on these tests.

## What counts as evidence?

* Joint success means a final target distance of at most 10 mm and a maximum displacement of either neighbor of at most 20 mm at every 240 Hz physics tick. The five actions include the probing stroke. Planning time includes proposal generation and approach checks. Rendering, registration, servo work and motion are separate.
* On every primary third push we restore the V148 return charge on the same shortlist. When the learned price changes the winner and that proposal survives approach, we execute two fresh pairs in opposite orders. Each pair shares the initial two-push history. Both arms retain the risk-aware feedback and new rotation predictor. These [action tests](../evidence_lab/impact.py) are conditional on a changed choice. Their results never increase the denominator of independent layouts. Repeated deployments also measure camera variation.
* [Permanent promotion](../evidence_lab/criteria.py) requires at least 82 primary passes and a positive lower 95% paired bootstrap bound against V148, no increase in breaches, planning P95 below 80 ms, and an upper 95% confidence bound below 10° on at least 30 four-push sequences. We require at least three distinct confirmed action changes across both repeats, one repeated win and no loss. Additional gates check historical prefixes, retention, qualification, all 12 physical repeats and each scene's active controller. V46 remains the repository fallback. These tests concern simulation only.

## Predeclared scenes

Each block starts at the indicated Low seed, increasing by one for High, West and East. Qualification starts at 164052, independent testing at 164062, controls at 164072 and the single-controller stream at 164082.

| Family | Target, neighbors | Friction | Lane rotation |
|---|---|---:|---:|
| Low | 110, 11, 4 | 0.274 | 0 |
| High | 113, 54, 10 | 0.454 | 0 |
| West | 108, 9, 2 | 0.348 | −0.095 rad |
| East | 112, 4, 54 | 0.402 | +0.095 rad |

The eight controls are V160, no new contact penalty or risk restriction, fixed servo mode, V148 return pricing, no extra images, V159 rotation with its original cadence, full V164 and a fresh repeat of full V164. The rotation ablation also removes the V163 trigger. Use the cadence ablation to separate sampling from model changes.

## Verify from the repository root

Use the [analysis environment](../CONTRIBUTING.md) with a local Isaac Sim installation. These commands compare existing results. The CUDA replay loads the simulator's Python runtime.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$root = 'reference/evidence'
python -B -m unittest discover -s tests -p 'test_evidence*.py'
python -B -m evidence_lab.interventions
python -B -m evidence_lab.returns_fit
python -B -m evidence_lab.freeze
python -B -m evidence_lab.routing $root
python -B -m evidence_lab.score $root
python -B -m evidence_lab.impact $root
python -B -m evidence_lab.route_audit $root
python -B -m evidence_lab.changes $root
python -B -m repeat_lab.twins $root
python -B -m steady_lab.sensing $root
python -B -m evidence_lab.spin_rollout $root
python -B -m repeat_lab.tails $root
& $sim -B -u evidence_replay.py $root
python -B -m evidence_lab.release $root
```

## Collect new runs

```powershell
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new164'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($block in 'gate','paired','ablate','deploy') {
    $extra = @()
    if ($block -eq 'paired') {
        python -B -m evidence_lab.routing $root --publish
        if ($LASTEXITCODE) { throw 'Qualification failed to run' }
        $extra = @('--studio')
    }
    foreach ($scene in 'low','high','west','east') {
        $dest = "$root/$block/$scene"
        & $sim -B -u evidence_franka.py $block --model $model --out $dest --split $scene --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$dest/complete.txt" -Raw).Trim() -ne 'OK') { throw $dest }
    }
}
$changed = @(python -B -m evidence_lab.impact $root --schedule)
if ($LASTEXITCODE) { throw 'Cannot read changed cases' }
foreach ($scene in $changed) {
    & $sim -B -u evidence_impact.py --renders 6 --model $model --split $scene --out "$root/impact/$scene"
    if ($LASTEXITCODE) { throw 'Replay failed' }
}
```

For fresh runs add `--publish` once to each verification command from scoring through release to write local receipts. Reuse the frozen historical weights and keep new output separate. Fresh rendering, contact outcomes and latency can vary.
