# V125–V128 · Can Franka see a collision before the push starts?

[Browse the experiment](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html) · [Results](DESCENT_RESULTS.md) · [Policy learning](DESCENT_LEARNING.md) · [Rotation and tilt](DESCENT_WORLD.md) · [Videos](DESCENT_VIDEO.md)

## A collision before the fourth push

In [V124 High 001](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#sweep), a straight descent along the commanded line appears to clear the red neighbor by 3.00 mm. The measured paddle drifts sideways. At physics tick 2107 the hand impulse first appears and the neighbor crosses its 20 mm displacement limit. At tick 2119 the neighbor reaches 45° tilt. The horizontal push starts at tick 2149, **175 ms after the breach**.

Replaying the inputs available before that approach gives a signed clearance of −2.42 mm along the fitted path and a maximum per-body risk of 73.58% for reaching 45° tilt. Either veto would reject this contact. This historical example comes from the development pool. It explains the design and supplies no evidence about the outcome of a replacement. See the [incident record](../reference/descent/incident.json) and [reconstruction](../descent_lab/incident.py).

## V125 · Predict the path and sweep the paddle

1. Fit a ridge regression from the commanded start XY to tool offsets at ticks 0, 44, 53, 58, 64, 72, 84 and 96. The basis includes hinges in radial reach. The [fit](../reference/descent/tracking/fit.json) uses 1,278 historical strokes from V120 and V124 with zero hand impulse through approach and descent. The 285 held-out strokes have a mean lateral error of 0.0152 mm across knots. This measures free motion in the simulator. Occlusion, object motion and forces during contact introduce other errors.
2. Sweep the axis-aligned 24 × 52 × 14 mm paddle between successive knots. Each object is a union of 26 × 26 × 32 mm tiles oriented using the RGB-D pose. The [continuous test](../descent_lab/sweep.py) uses 15 static separating axes and six additional cross products with the segment direction, skipping degenerate axes. This catches intersections between knots.
3. For each tile and segment take the maximum signed separation over normalized axes. Then take the minimum over tiles and segments. Positive values give a lower bound on Euclidean clearance. Negative values indicate overlap in the model. The estimate covers a translating paddle and fixed objects along each linear segment. Other arm links, paddle rotation and arbitrary motion between observations remain outside this test.

## V126 · Check the approach while there is room to withdraw

The [execution loop](../descent_lab/arm.py) preserves the common first probe. For later approaches it acquires a fresh [RGB-D exposure](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#vision) 44 ticks into the 96-tick descent at 240 Hz. Encoder forward kinematics gives the current paddle position. An exponential correction with a 20-tick time constant brings the forecast back toward the nominal tracked path.

For a visible body we extrapolate one quarter of its observed XY change, capped at 1 mm. Motion above 4 mm invalidates the previous verification and ends the attempt. If registration fails, the last pose remains in use and that body's required margin doubles from 2 to 4 mm. A lost pose at a regular decision boundary stops the episode. These two situations have different semantics.

On rejection Franka rises for 72 ticks and parks for 156 ticks before moving sideways toward another contact. One replacement is allowed from the previously verified queues. It must start at least 4 mm away from the rejected contact and exceed each updated margin by at least 0.5 mm. It receives its own camera check. A second rejection or an empty replacement set ends the episode. The scorer includes the entire retreat in peak drift and final error, including a retreat with no subsequent push.

In [Low 021, push 3](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=low-21&push=3#vision), the first exposure had no fresh body pose. Estimated clearance to the green neighbor was 1.89 mm. Franka withdrew, chose the second contact, saw green on the next exposure and measured a 14.81 mm forecast gap. V128 finished 8.96 mm from the goal with 12.03 mm peak drift. V124 also passed this layout. The example verifies recovery in an independent trial without assigning it a success gain.

### Four withdrawals in 108 independent starts

The new controller requested and physically executed a replacement in four layouts. At each of these four first checks, registration returned **zero fresh poses**. The controller used the prior poses, joint measurements and 4 mm margin for missing data. It did not observe a moving obstacle on those frames. Only 86 of all 293 checks recovered all three poses. Three of the four layouts with a withdrawal eventually passed. The final outcomes on the paired starts show why a successful maneuver and a successful task need separate counts.

| Case | V124 | V128 | V128 miss | V128 peak drift |
|---|---|---|---:|---:|
| [Low 021](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=low-21&push=3#vision) | Pass | Pass | 8.96 mm | 12.03 mm |
| [High 026](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=high-26&push=4#vision) | Pass | Pass | 8.38 mm | 17.60 mm |
| [East 003](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=east-3&push=2#vision) | Miss | Pass | 8.11 mm | 18.41 mm |
| [East 010](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retry#film) | Miss | Miss | 26.93 mm | 16.27 mm |

## Withdrawal test

The [controlled exercise](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#practice) uses the archived **V124 Low 016** state after four pushes. We restore poses and velocities in a fresh simulation and deliberately start with the original verified contact. The unforced V128 ranking is logged separately. The live sensor callback then decides whether to withdraw and what to execute. [Replay code](../descent_lab/recovery.py) reconstructs both decisions from the camera frames and joints and checks for actual upward travel and agreement with the command log. The [audit](../reference/descent/example/audit.json) covers only this suffix. Solver caches restart at the checkpoint. This exercise is excluded from all independent scores.

The first check estimated 1.77 mm of clearance with a 2 mm requirement. Franka rose 37.33 mm, changed from candidate one to three and confirmed 17.73 mm on the second check. The final miss was 6.14 mm and peak neighbor displacement during this suffix was 9.88 mm relative to the original layout. Without the intervention the ranking would already have chosen candidate three. [Watch the two exposures](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?film=retreat#film).

## V127 and V128 · How a prediction changes a command

The [MPC adapter](../descent_lab/planner.py) starts from V124's verified candidates. For pushes two and three a policy trained on executed alternative continuations can shift each candidate's cost by up to 4 mm in either direction. V127 supplies three signed angular hypotheses, extreme-error probability, spread and per-body tilt probabilities. The new layer applies the following rules before the descent.

| Input | Effect on the next command |
|---|---|
| Minimum swept margin `g` in mm | Reject below 1.2 mm. Otherwise add `0.6 × max(0, 4 − g)` mm. |
| Highest per-body probabilities `p15` and `p45` | Reject at `p45 ≥ 0.35`. Add `min(18, 9 × p15 + 20 × p45)` mm. At `p15 ≥ 0.1` request at least 30 Hz servo feedback. |
| Angular uncertainty | Add `2 × P(extreme) + 0.02 × min(30, spread in degrees)` mm. |
| No surviving queue | Stop. A rejected action is never silently restored. |

The winning command updates the cached route, predicted response and feedback request. The planner executes only the first action and observes again. Risk is a learned estimate. The setup provides no hardware safety guarantee.

## Evaluation contract

The [freeze record](../reference/descent/freeze.json) binds code, model files and training receipts before qualification. [Layout generation](../descent_lab/robot.py) separates historical exploration, 12 qualification layouts, 108 primary layouts and 12 additional control layouts. Each primary condition has 27 identical starts for V124 and V128. The shape library is familiar. Shape combinations, friction settings and initial layouts change.

| Scene | Friction | Shape IDs in target, red, green order | Lane rotation |
|---|---:|---|---:|
| Low | 0.248 | 108, 9, 2 | 0 |
| High | 0.464 | 107, 4, 54 | 0 |
| West | 0.329 | 103, 2, 10 | −0.14 rad |
| East | 0.403 | 105, 11, 4 | +0.14 rad |

Success requires a final target error at most 10 mm and both neighbors within 20 mm of their own starting points at **every physics tick**. The budget is five pushes including the probe. Planning time includes search, model and solver evaluation, the pre-contact decision, encoder kinematics and any replacement search. It excludes camera rendering, image registration, servo updates and arm travel. A retreat adds 428 physics ticks before the next attempt. The planning budget alone cannot quantify this delay.

The 72 physical ablations compare six variants on the same 12 extra layouts. `nosweep` removes the initial geometric fee and veto while retaining the live check. `novision` removes the pre-contact exposure and retreat decision. `notip` removes the new tilt fee, veto and feedback escalation. `nolearn` removes the paired policy correction. `nospin` uses the earlier angular forecast while preserving the new tilt path. `full` includes all updates. Changing the ranking on a recorded set is a diagnostic only. Physical controls execute each policy from reset.

The [automatic decision](../descent_lab/criteria.py) requires at least six qualification passes, no qualification regression, retained learning, at least 82 primary passes and a gain over V124, no extra drift breaches and planning P95 below 80 ms on both panels. Four-step stability requires at least 30 complete sequences and an upper 95% bound below 10°. [Qualification](../reference/descent/gate/results.json) already prevents promotion. Both arms passed 6 of 12, breaches fell from three to zero and planning P95 rose from 85.61 to 94.70 ms. The deployment selector retains V46. V124 remains the experimental comparator.

## Where the paired runs diverged

Of the 16 layouts that regressed, 10 missed only the goal, one exceeded only the displacement limit, and five failed both criteria. [The paired audit](../reference/descent/divergence.json) separates two questions. Did the new controller change the inherited selection on its own candidate set or withdraw? How close were the two runs **before** a new rule could intervene?

| V128 behavior anywhere in a layout | Layouts | Gains | Losses |
|---|---:|---:|---:|
| Changed the final queue index, stopped in place of a verified choice, or withdrew | 15 | 2 | 1 |
| Retained its inherited choices without withdrawal | 93 | 1 | 15 |

Keeping the inherited index in the V128 run does not imply identical commands across runs. The two arms start from equal assigned poses but take fresh images, run feedback independently and may receive different subsequent candidate sets. These categories depend on what happened during execution. A causal comparison would need repeated restarts from the same measured states.

| Maximum XY separation within each pair | Median | P95 | Maximum |
|---|---:|---:|---:|
| Body positions at reset | 0.0000 mm | 0.0002 mm | 0.0007 mm |
| Initial RGB-D body estimates | 0.040 mm | 0.163 mm | 0.326 mm |
| Start or end of the shared probe command | 0.008 mm | 0.037 mm | 0.047 mm |
| Body positions immediately after the probe | 0.277 mm | 1.894 mm | 8.335 mm |

The largest separation came from High 006, where both arms passed. This variation makes small changes in single-run results difficult to attribute. A useful next experiment would hold the first RGB-D input and probe command fixed, then repeat each controller from a shared post-probe checkpoint. Keep a separate end-to-end panel with live sensing to measure how the full system behaves.

## Can the rules detect real contacts?

We [replayed the new predictors](../descent_lab/shadow.py) on all 295 post-probe approaches actually executed by V124 on these 108 starts. For each action, prediction uses the observed state and prefix available before motion. The independent labels come from the measured hand impulse during the next 96 descent ticks and the largest body tilt during the entire stroke.

There were **zero descent contacts** above 10⁻⁷ N·s per body per tick and **zero 45° events** in those strokes. The vertical model raised zero clearance warnings at 1.2 mm. The swept model raised one, on West 018 push two. The tilt veto raised two, including the same stroke and East 010 push three. [Inspect the margin tradeoff](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#shadow) or [download all forecasts](../reference/descent/shadow.json). Sensitivity on independent positives remains unknown. Ordinary neighbor drift can occur during a push without a descent contact or a tip.

### A controlled scan around the missed descent

To observe both contacts and clear approaches, we restored the historical High 001 state after three pushes. In [21 fresh simulator runs](../reference/descent/boundary/audit.json) the commanded X offset varied from −6 to +14 mm in 1 mm increments. Each run used a fresh RGB-D observation and recorded predictions before motion. Every approach proceeded through all 96 descent ticks, even when a model predicted a collision. The run stopped before the horizontal push. This is a simulation-only component test designed after observing the scarcity of events in the primary panel.

| Rule | Contacts flagged out of 14 | Contacts missed | Warnings on 7 clear approaches |
|---|---:|---:|---:|
| Nominal vertical line, 1.2 mm margin | 5 | 9 | 0 |
| Fitted sweep, overlap only | 11 | 3 | 0 |
| Fitted sweep, frozen 1.2 mm margin | 13 | 1 | 0 |

At +8 mm the model estimated 1.86 mm of clearance, but a hand impulse appeared at descent tick 50. Peak neighbor displacement there was only 0.06 mm. Across the scan, five approaches reached 45° and two exceeded the 20 mm displacement limit. [Select any offset](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html#boundary) to see the measured impulse, drift and tilt. All offsets share one historical start. These results measure local behavior and cannot establish a population detection rate.

## Reproduce

The [portable review](../examples/v128-review.zip) runs with standard Python. Use `python -I -S -B v128-review.zip` from the download directory. The full workflow uses [the repository setup](../CONTRIBUTING.md), a native C++17 verifier, CUDA and PyTorch. The recordings used Windows, an RTX 4090 and Isaac Sim 6.2.0-rc.14. The pre-test hashes of three legacy sources include a final CRLF after LF lines. Git preserves their exact bytes via [attributes](../.gitattributes). Disable automatic newline conversion in your editor for these files during verification. From the repository root, set the paths to the local installation and verify the published data without writing new receipts.

```powershell
$env:ISAAC_SIM_ROOT = 'C:/omninverse'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$root = 'reference/descent'
python -B -m unittest discover -s tests -p 'test_descent*.py'
python -B -m descent_lab.checkpoint
python -B -m descent_lab.tracking
python -B -m descent_lab.learn_train
python -B -m descent_lab.spin_windows
python -B -m descent_lab.spin_fit
python -B -m descent_lab.incident
python -B -m descent_lab.shadow
python -B -m descent_lab.divergence
python -B -m descent_lab.boundary
python -B -m descent_lab.freeze
python -B -m descent_lab.promotion --gate
python -B -m descent_lab.score $root
python -B -m descent_lab.score_rollout $root
python -B -m descent_lab.score_replay $root --workers 1
python -B -m descent_lab.score_report $root
python -B -m descent_lab.learn_audit
python -B -m descent_lab.spin_audit
python -B -m descent_lab.recovery
python -B -m descent_lab.promotion
```

For fresh physical recordings keep the frozen models, choose an unused output directory and run one simulator at a time. Runtime, contact outcomes and image registration can vary. The last commands score the new panel locally. They leave the public model selection unchanged.

```powershell
$sim = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$model = 'reference/rescue/learning/weights.npz'
$dest = 'runs/new128'
foreach ($block in 'checkpoints','gate','paired','ablate') {
    foreach ($split in 'low','high','west','east') {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u descent_franka.py $block --out "$dest/$block/$split" --split $split --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $split" }
    }
    if ($block -eq 'gate') { python -B -m descent_lab.promotion --root $dest --gate --publish }
}
python -B -m descent_lab.score $dest --publish
python -B -m descent_lab.score_rollout $dest --publish
python -B -m descent_lab.score_replay $dest --workers 1 --publish
python -B -m descent_lab.score_report $dest
& $sim -B -u descent_example.py --out "$dest/example" --split low --model $model --renders 6 --studio
python -B -m descent_lab.recovery --root "$dest/example" --publish
python -B -m descent_lab.shadow --root $dest --publish
python -B -m descent_lab.divergence --root $dest --publish
& $sim -B -u descent_scan.py --out "$dest/boundary" --split high --model $model --renders 6
python -B -m descent_lab.boundary --root "$dest/boundary" --publish
```

Run `python descent_deploy.py --sim $sim --split low --out runs/selected128` to exercise the published selection on a qualification layout. For the browser export see [site maintenance](WEBSITE.md#v128-evidence).
