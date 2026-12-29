# V140 · From contact to lift

[Results](PHASE_RESULTS.md) · [Forecast explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html#drift) · [Videos](PHASE_VIDEO.md) · [Portable review](../examples/v140-review.zip) · [Raw measurements](../reference/phase/)

## Why evaluate the lift?

In [V136](PIVOT_EFFECTS.md), two of nine new lateral contacts crossed the 20 mm drift limit. Both violations began during pushing and reached their maximum during lift. This study asks whether a forecast of the entire contact, combined with a learned cost for later actions, changes which commands Franka issues.

A useful counterexample appeared on **East 002 in qualification**. The new controller predicted a 13.26 mm peak on push three. The measured maximum reached 19.48 mm while pushing, then 20.08 mm during lift. The qualification split is separate from the 108 paired starts. This single crossing is enough to block promotion because the reference incurred no qualification violations.

## What the robot sees and predicts

1. The [V136 equipment and reset procedure](PIVOT_CONTROL.md) provide two calibrated RGB-D views, a scan of each colored tabletop piece, measured joint positions, a goal and the paddle impulse after each stroke. Each layout has one physical probe. The two arms restore that checkpoint with the same sensor history and drive state, then act independently. Contact caches can differ across restores.
2. The [search](../phase_lab/fast.py) combines the GPU proposals, learned lateral alternatives and material verifier. V136 can end expansion after a two-command route with predicted peak drift ≤18 mm. V140 requires ≤15 mm, a nominal target error ≤9 mm and at least 60% predicted hit mass across the material hypotheses. The inherited search still controls available depth, feasibility and stopping. The rule uses the current physical predictions and avoids timing-dependent actions.
3. The [V137 ensemble](PHASE_CONTACT.md) predicts the three body centers at one third, two thirds and the end of the push, at lift end and at settling. Four phase peaks track the farther neighbor relative to reset. The [V138 classifier](PHASE_RISK.md) estimates the chance of crossing 20 mm anywhere in this stroke. A separate [constrained policy](PHASE_POLICY.md) learns long-term returns and costs from historical executions, including failed branches. Its offline updates finish before the benchmark.
4. [V139](PHASE_SPIN.md) infers the chance of a signed momentum reversal within 100 ms of peak angular speed. A gated visual update uses the history of completed actions and observations. Each feasible first command receives an orientation estimate and angular risk price. The [multistep audit](PHASE_WORLD.md) forecasts on the actual commands without receiving new images inside the sequence. Forecasting from a later image shortens the horizon.
5. The [planner](../phase_lab/planner.py) passes the chosen queue through the approach check, including a second RGB-D view when the arm hides a body. A replacement after withdrawal must satisfy the same vetoes. During execution the [V134 controller](PIVOT_LATERAL.md) adjusts the request as new poses arrive. The drift score includes the lift, park, settling and any aborted approach.

The simulator records true positions at 240 Hz for labels, resets and scoring. At inference the new models use registered poses, nominal trajectories, estimates of physical properties and the available command history. Generalization here means new layouts and combinations of known shape tiles in four simulated scenes. Real hardware and arbitrary household objects remain untested.

## How a forecast changes a command

For a feasible first stroke with calibrated probability $p$ and predicted peak $m$ in mm, the added risk price in mm is

$$
\min(20,18p+0.5\max(0,m-15)).
$$

A probability at or above 0.70 blocks a candidate. The high cutoff is an emergency check and rarely triggers at the observed probability scale. The [return adjustment](PHASE_POLICY.md) is bounded from −6 to +10 mm. The robot chooses the lowest total cost that passes the material, approach, tilt and risk checks. A small predicted risk is no guarantee of safe motion. [Repricing a fixed set](PHASE_EFFECTS.md) identifies direct changes of proposal. Only a new physical rollout measures the effect of executing another action.

## Independent panels

| Panel | Starts | Controllers per start | Runs |
|---|---:|---|---:|
| Qualification | 12 | V136, V140 | 24 |
| Paired | 108 | V136, V140 | 216 |
| Controls | 12 | Four removals and V140 | 60 |

| Test family | Target, red, green shape IDs | Target friction | Lane rotation | Seed |
|---|---|---:|---:|---:|
| Low | 104, 4, 9 | 0.275 | 0 | 140062 |
| High | 105, 10, 2 | 0.441 | 0 | 140063 |
| West | 107, 9, 54 | 0.325 | −0.085 rad | 140064 |
| East | 103, 2, 11 | 0.398 | +0.085 rad | 140065 |

The [generator](../phase_lab/robot.py) checks for duplicate starts across the archive. There are 27 paired layouts per family, three qualification layouts using historical shape sets and three additional layouts for controls. Family differences mix geometry, friction and lane direction. The budget is five strokes including the probe. A pass requires a final target distance ≤10 mm with neither neighbor farther than 20 mm from reset at any tick.

| Removal | Change relative to V140 |
|---|---|
| `norisk` | Remove the next-stroke risk charge and probability veto |
| `norl` | Remove the long-term return and cost adjustment |
| `nospin` | Use the previous V135 orientation model |
| `nodepth` | Use the V136 search depth rule |

Both price removals keep computing the associated forecasts for audit. The ablations measure decisions with a term removed and do not isolate the runtime of that model. V136 runs first in every test pair. Machine load and order can affect latency. P95 includes all planning calls, stops, approach checks and forward kinematics. It excludes image acquisition, pose registration, servo execution and arm motion.

## Deployment

The [frozen record](../reference/phase/freeze.json) binds 118 sources, 32 model inputs and seven training artifacts. The [rule](../phase_lab/criteria.py) requires the historical policy and critic checks, at least six qualification successes while matching or beating V136, and at least 82 of 108 independent passes with a strict improvement. Both panels require planning P95 below 80 ms and no extra neighbor violations. At least 30 complete four-step predictions are needed with the 95% interval's upper end below 10°. The [result](../reference/phase/promotion.json) controls the [deployment launcher](../phase_deploy.py), which retains V46 on any failed check or incomplete evidence. Failure permits the preplanned tests to finish without replacing the default policy.

## Verify the published evidence

For a lightweight recount use the [portable instructions](PHASE_RESULTS.md#recount-the-trials). For full replay use the [repository environment](../CONTRIBUTING.md), PyTorch, the C++17 verifier and CUDA. The original physics run used Isaac Sim 6.2 on Windows. Keep the archived line endings and model files intact for the freeze check. Run the following from the repository root, with the Python environment for analysis active. Change the Sim path to your local installation.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'reference/phase'
python -B -m unittest discover -s tests -p 'test_phase*.py'
python -B -m phase_lab.contact_fit
python -B -m phase_lab.contact_risk
python -B -m phase_lab.safe_fit
python -B -m phase_lab.spin_windows
python -B -m phase_lab.spin_fit
python -B -m phase_lab.freeze
python -B -m phase_lab.promotion --gate
python -B -m phase_lab.score $root
python -B -m phase_lab.score_replay $root --workers 1
python -B -m phase_lab.contact_audit $root
python -B -m phase_lab.spin_rollout $root
python -B -m phase_lab.spin_audit --root $root
python -B -m phase_lab.score_report $root
python -B -m phase_lab.promotion
python -B -m tools.phase_replay_video $root --verify
```

## Rerun in Isaac Sim

Use a new directory for every run. Run the four families serially on one GPU. Keep the published inputs for the fixed models. To inspect just one paired start add `--count 1` to the simulator command and use `python -B -m phase_lab.score $dest --block paired --split low --partial`. The complete commands below expect all cases. Kit, GPU timing and contact trajectories can vary across runs.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new140'
if (Test-Path -LiteralPath $dest) { throw 'Choose an unused destination' }
python -B -m phase_lab.freeze
if ($LASTEXITCODE) { throw 'Frozen inputs differ' }
foreach ($block in 'gate','paired','ablate') {
    $extra = @()
    if ($block -eq 'paired') { $extra = @('--studio') }
    foreach ($family in 'low','high','west','east') {
        $out = "$dest/$block/$family"
        & $sim -B -u phase_franka.py $block --out $out --split $family --model $model --renders 6 @extra
        if ($LASTEXITCODE -or (Get-Content "$out/complete.txt" -Raw).Trim() -ne 'OK') { throw "Check $out" }
    }
    if ($block -eq 'gate') {
        python -B -m phase_lab.promotion --root $dest --gate --publish
        if ($LASTEXITCODE) { throw 'Incomplete qualification' }
    }
}
python -B -m phase_lab.score $dest --publish
python -B -m phase_lab.score_replay $dest --workers 1 --publish
python -B -m phase_lab.contact_audit $dest --publish
python -B -m phase_lab.spin_rollout $dest --publish
python -B -m phase_lab.spin_audit --root $dest --publish
python -B -m phase_lab.score_report $dest
```

To check the published default on one qualification layout, run `python -B phase_deploy.py --sim $sim --split low --out runs/selected140` with a fresh output directory. That run is excluded from the 108 pairs.
