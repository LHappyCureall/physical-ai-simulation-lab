# V113–V116 · Acting before the last push

[Interactive study](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html#trials) · [Independent results](RESERVE_RESULTS.md) · [Reach model](RESERVE_REACH.md) · [Angular model](RESERVE_WORLD.md) · [Films](RESERVE_VIDEO.md)

[V112](RESCUE_RESULTS.md) recovered an executable action after all four failed searches. Three of those recoveries came on push five. The target remained outside the 10 mm goal disk in all three. The other attempt ended close enough, but a neighbor crossed the 20 mm limit later. Five of the 15 historical breaches first occurred as the paddle lifted.

We kept the **same five actions**, including the opening probe. V116 asks whether the current pace will leave enough pushes to finish. It also checks how much farther the neighbors might move as the paddle loses contact.

## V113 · Reach with time for a correction

The [online model](../reserve_lab/reach.py) uses RGB-D centers, the goal, the estimated friction and the number of remaining pushes. For distance $d$ in millimeters and $r$ remaining actions, the reference progress is $\max(0,d-10)/r$. A historical action falls behind if it fails to meet this quota or breaches the displacement limit. The network predicts this probability, terminal joint success, positive terminal excess over the goal tolerance and signed progress.

[Training](RESERVE_REACH.md) used archived executions through V112. Two successive updates incorporated later results, with a retention check after each update. The [frozen generator](../reference/rescue/learning/weights.npz) still supplies second-push contacts. No qualification, evaluation or ablation outcome from V116 updated a deployed weight.

On pushes three and four, predicted urgency of at least 40% **or** expected terminal excess of at least 6 mm opens up to 81 extra rays. The [planner](../reserve_lab/planner.py) varies nine directions, three lever arms and three travel settings, checks the scanned geometry and drops exact duplicates. The new options compete inside the current GPU shortlist budget. After a nominal rollout, the network also scores predicted next poses. Its centered adjustment is limited to ±3 mm of equivalent cost. The training poses for this head came from verified execution logs. Online nominal poses can be less accurate.

An expanded search, a verified queue and a new physical contact are three different events. In each decision log, `horizon.reserve.active` marks expansion and `horizon.reserve.selected` marks an issued early contact. If no primary plan passes, V109 can still run its single short retry. The same lift constraint covers this retry. The next action always requires a new observation.

## V114 · Push, release and settle

The [lift calibration](../reserve_lab/lift.py) reads 847 post-probe actions from 324 earlier layouts. For each action, its label is the positive difference between the peak drift during lift and the peak up to the start of lift. A held-out reconstruction using V104 and V108 to predict V112 covered 76.2% of the historical increases. The [final table](../reference/reserve/lift.json) includes the V112 history too.

For each stage and each material hypothesis, the controller takes the greater of the implicit solver's substep peak and the corrected endpoint displacement. It compares that value with the preceding displacement. Three groups separate predicted growth at 2 and 8 mm. Another group distinguishes substantial neighbor motion with less than 2 mm target motion. The table estimates the 75th percentile of extra travel, shrinks sparse groups toward their pooled quantile and enforces nondecreasing margins. To avoid repeatedly charging a stationary neighbor, the extra margin cannot exceed 0.1 mm plus 48% of forecast growth.

A queue fails if any protected peak exceeds 20 mm. This is a predictive constraint. Only the measured trace establishes compliance. The [independent score](../reserve_lab/score.py) checks each body at all 240 Hz ticks, including descent, push, lift, park and settle. A later return inside the boundary cannot erase an earlier breach.

### Additional diagnostic after observing a tip

On [West 001](https://lhappycureall.github.io/physical-ai-simulation-lab/reserve.html?layout=west-1&push=3#release), one neighbor fell on its side and the camera could no longer register it after push three. The controller stopped with 34.06 mm of target error. Neither neighbor's horizontal displacement exceeded 13.35 mm. We kept this failure and added a diagnostic for every trial. The simulator records the angle between the local upward axis and world vertical. We flag a peak of 45° or more and separately count tilted final poses. This post-hoc check does not change the controller, the promotion criteria or the original score.

## V115 and V116 · Angular feedback during execution

The [three-mode predictor](RESERVE_WORLD.md) combines negative, unresolved and positive vertical angular momentum. Historical extreme errors receive additional weight. A paired training control omits this weighting. The chosen first command gets a warning estimate even if its cost margin made rescoring unnecessary. A radius of at least 20° or a tail probability of at least 0.15 raises the next adaptive search budget by six slots.

The [camera policy](../reserve_lab/servo.py) requests 15 Hz for ordinary post-probe actions and 30 Hz when one of the following holds.

- The angular radius reaches 24° or the estimated chance of error over 30° reaches 0.15.
- A first-stage raw peak reaches 14 mm, or the arm moves a neighbor.
- The reach model activates a wider search, or the solver needs a short retry.

The first update comes 200 ms after the forward stroke starts. Sampling continues through the lift. The controller uses only registered RGB-D poses and completed-stroke hand impulses for feedback. It estimates additional outward movement from successive visible positions, retains prior peaks through occlusions and can request a shorter endpoint. During lift it permits only retreat along the push axis. The rate limiter still acts on these requests. [The audit](../reserve_lab/release.py) reproduces the requested corrections, counts visible neighbors and aligns both policies to the lift transition. A changed request need not change the physical outcome.

## Test design

The [schedule](../reserve_lab/robot.py) checks for duplicate resets through V112 and across all new panels. Qualification uses 12 fresh starts in the prior scene family. The primary comparison uses 27 new layouts per scene. Each assigned start runs V112 followed by V116 with independent sensor observations. Shapes appeared in earlier work. The new combinations vary shape, approach direction and material together.

| Scene | Target, red and green IDs | Friction | Added lane rotation in radians |
|---|---|---:|---:|
| Low | 103, 2, 9 | 0.252 | 0 |
| High | 107, 4, 54 | 0.438 | 0 |
| West | 100, 10, 4 | 0.327 | −0.145 |
| East | 105, 2, 11 | 0.406 | +0.145 |

On 12 additional starts the robot executes five controllers separately. `noearly` removes the remaining-budget predictor, extra rays and cost adjustment. `nolift` restores the earlier drift bound and camera policy. `norisk` removes angular scoring and warnings. `fixed` keeps a fixed ordinary shortlist of 40, with the V112 feasibility expansion still available. `full` is the deployed experiment. The physical ablations test these packages of changes.

[Promotion rules](../reserve_lab/criteria.py) and [model hashes](../reference/reserve/freeze.json) were fixed before the independent trials. A challenger needs at least 6 qualification passes and as many as V112, then at least 82 independent passes and more than V112. Neither panel allows more drift breaches. Both require planning P95 below 80 ms. The two training updates must pass retention. At least 30 complete four-step sequences must support a 95% upper confidence limit below 10°. The selector retains the established V46 default if any check fails. V112 is the latest experimental comparator.

## Reproduction

Use the project [setup](../CONTRIBUTING.md) and the repository root. Start with the [portable review](../examples/v116-review.zip) for outcome checks. To replay published sensor data, use a CUDA environment with the native verifier on PATH. The original run used local Isaac Sim 6.2.0-rc.14 and an RTX 4090. Planning time includes screen synchronization and retries. Image capture, registration, warmup and arm motion are measured separately or excluded.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/reserve'
python -B -m unittest discover -s tests -p 'test_reserve*.py'
python -B -m reserve_lab.lift
python -B -m reserve_lab.reach_train
python -B -m reserve_lab.spin_windows
python -B -m reserve_lab.spin_fit
python -B -m reserve_lab.score $root
python -B -m reserve_lab.score_rollout $root
python -B -m reserve_lab.score_replay $root --workers 1
python -B -m reserve_lab.reach_audit
python -B -m reserve_lab.release
python -B -m reserve_lab.spin_audit
python -B -m reserve_lab.promotion
```

For **new physical executions** choose an empty output directory and set the path to your Isaac Sim launcher. The following uses the published weights. Keep published reference files in place. Scoring a new panel need not reproduce every physical tick or timing.

```powershell
$sim = 'C:/omninverse/python.bat'
$dest = 'runs/new116'
$model = 'reference/rescue/learning/weights.npz'
foreach ($block in 'gate','paired','ablate') {
    foreach ($split in 'low','high','west','east') {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u reserve_franka.py $block --out "$dest/$block/$split" --split $split --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $split" }
    }
    if ($block -eq 'gate') { python -B -m reserve_lab.promotion --root $dest --gate --publish }
}
python -B -m reserve_lab.score $dest --publish
python -B -m reserve_lab.score_replay $dest --workers 1 --publish
python -B -m reserve_lab.score_rollout $dest --publish
python -B -m reserve_lab.release --root $dest --publish
python -B -m reserve_lab.score_report $dest
```

For an isolated check of the published default, run `python reserve_deploy.py --sim $sim --split low --out runs/selected116`. This single qualification start is excluded from the results. See [film production](RESERVE_VIDEO.md) and [website export](WEBSITE.md#v116-evidence).
