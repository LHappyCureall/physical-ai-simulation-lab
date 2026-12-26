# V97–V100 · Which object should Franka push next?

[Experiment](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html) · [Results](TANDEM_RESULTS.md) · [Branch learning](TANDEM_LEARNING.md) · [Angular transfer](TANDEM_WORLD.md) · [Films](TANDEM_VIDEO.md) · [Reproduction](#reproduction)

After a probing stroke Franka has four actions left. It can advance the yellow target, or it can clear a lane by moving one of its neighbors. Moving a neighbor may improve the approach angle but consumes one action and some of the 20 mm displacement allowance. In [V96](LATERAL_WORLD.md), four of the five extreme four-step errors came after a second push directed at a neighbor. Those eight neighbor-first sequences also had different layouts. V97 tests the choice by restarting the arm after the probe.

## What is unified?

At each decision the [controller](../tandem_lab/planner.py) sees a pose for each scanned shape, an estimated friction and mass distribution, and a history of observed responses and hand impulses. It combines a common contact solver with learned predictors for distinct quantities.

| Stage | Signals | Use in closed-loop MPC |
|---|---|---|
| [V97](../tandem_lab/explore.py) | Post-probe pose and verified alternative queues | Learn the eventual effects of two different first commands from a matched physical prefix |
| [V98](TANDEM_WORLD.md) | Contact geometry, angular momentum and impulse changes, predicted path | Bound the influence of uncertain rotations and charge for extreme error risk |
| [V99](#joint-position-and-drift-cost) | Longitudinal and lateral errors, spread and peak neighbor drift | Trade target accuracy against remaining clearance on every post-probe action |
| [V100](TANDEM_LEARNING.md) | Measured terminal outcomes and discounted returns | Rank second-push choices by long-term controllability, then replan from fresh images |

The full system is a modular controller. The learned rotation correction targets yaw on a tabletop. We measure the resulting three-dimensional orientation error on SO(3). The planner issues one command at a time and can update the target approach using 7.5 or 15 Hz visual feedback. Ground-truth states supply training labels and evaluation metrics. Actions in the primary evaluation use RGB-D estimates. Offline branch restoration additionally uses simulator state to recreate the same prefix.

## Physical restarts

**Exploration.** For each of four V96 families, the [schedule](../tandem_lab/explore.py) inspects the second-push candidate lists of the first 22 historical layouts. Each candidate must have a different first command from the archived choice and must pass the physics checks. The search favors moving a different body, then the lowest extra predicted cost. It takes the first eight contrasts per family in this ordering. No terminal outcome enters selection.

The [restoration routine](../budget_lab/branch_arm.py) restores positions, orientations, body velocities and Franka joint state at the end of push one. Each branch receives a fresh image. Only the disputed command is forced. The remaining actions follow the same frozen V96 controller. The execution order alternates. The [audit](../tandem_lab/explore_audit.py) checks the archived hashes, common prefix, restored state, estimated joint velocities, object properties, contact legality, every subsequent decision and visual correction.

| V97 training continuations | Joint passes | Drift breaches | Mean final error |
|---|---:|---:|---:|
| Repeated choice | 18/32 | 6 | 11.73 mm |
| Alternative | 19/32 | 5 | 14.73 mm |
| Target in the 19 object switches | 7/19 | 4 | 15.84 mm |
| Neighbor in the same 19 switches | 8/19 | 4 | 18.10 mm |

The alternative gained three passes and lost two. [Repeating the original command](../reference/tandem/explore/results.json) changed eight outcomes relative to the archive. The largest final position discrepancy over the three bodies was 37.50 mm. The restart does not restore all solver caches, and later images and actions can differ. These samples support training under contact variability. They provide weak evidence for a universal rule about which object to move.

**Held-out follow-ups.** A separate [selection rule](../tandem_lab/fork.py) takes three V100 layouts per family. It prioritizes cases where the new ranking changed the command from the lowest original cost in the same pool. Remaining slots favor an alternative on another object, then any distinct approved command. Ties use ascending layout ID. Both continuations switch back to V100 after the forced contact. These 12 pairs are excluded from learning, calibration, policy selection and the primary counts. The [second-push explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#forks) lets readers switch between both restart populations.

The [12 held-out pairs](../reference/tandem/forks/results.json) yielded six passes and one breach for the selected commands, four passes and three breaches for the alternatives. The two verdict changes were both additional comparisons, Low 000 and Low 025. On all 12 repeats the selected command reproduced its archived verdict, though the largest final position difference across the three bodies was 31.66 mm.

The four cases below exhaust the second-command reversals on the independent panel. In each row the arm starts from the same post-probe state and uses V100 feedback after either contact. Each cell gives the final goal error followed by peak neighbor drift in millimeters.

| Restored decision | V100 choice | Original-cost choice | Joint outcome |
|---|---:|---:|---|
| [High 000](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=high-0&push=2&term=base#trials) | 6.25 / 16.17 | 9.58 / 16.29 | Both passed |
| [High 006](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=high-6&push=2&term=base#trials) | 2.75 / 12.22 | 4.90 / 17.48 | Both passed |
| [High 018](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=high-18&push=2&term=base#trials) | 2.89 / 3.09 | 1.53 / 7.51 | Both passed |
| [East 010](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=east-10&push=2&term=base#trials) | 26.72 / 15.68 | 18.75 / 18.53 | Both missed |

On High 000 the two independently observed primary episodes finished in four and five pushes. Both restored continuations took three more actions after the probe. None of the four rerankings produced a change in the joint verdict under restoration. This distinction matters when interpreting the films and the model's value estimates.

## Joint position and drift cost

The reference line joins the observed target at reset to its goal. Let $a$ and $b$ be the absolute longitudinal and transverse components of the predicted endpoint error, in millimeters. The solver keeps its existing five material hypotheses and excludes a queue when predicted peak neighbor drift exceeds 20 mm. From push three it also admits the [V94 side and diagonal contacts](../lateral_lab/actions.py).

A 10 mm radius determines goal success. For ranking we reserve 2 mm for execution error. Define $r(x)=\sqrt{\max(64-x^2,0)}$ and $[x]_+=\max(x,0)$. With $b_1$ the absolute transverse error just after the first planned action, the additional geometry cost in millimeters is

$$
G=\min(5,0.18[a-r(b)]_+ + 0.22[b-r(a)]_+ + 0.06[b_1-10]_+).
$$

An offset on one axis reduces the tolerance on the other. For the largest predicted drift $p$ across the queue and first-command spread $s$ across material hypotheses, the reserve cost is

$$
D=\min(6,[p+0.30\min(s,10)-15]_+(0.46+0.25G/5)).
$$

The V100 ranking adds $G+D$ on pushes two through five. At push two the new [learned heads](../tandem_lab/learn.py) contribute centered adjustments of up to ±3 mm for joint outcome and ±2 mm for expected return. Later pushes use the V96 lateral and return heads. Only feasible choices compete. The selected queue updates the move count, target response history and warm start exactly once.

### When can we skip angular inference?

V98 adds a signed fee bounded by 1 mm per plan. A gap strictly greater than 2 mm between the cheapest two feasible queues cannot change sign under any such pair of fees. [The shortcut](../tandem_lab/planner.py) checks this condition four times, with the prior score, the full score, the score without joint costs and the score without the new return adjustment. All four checks must pass. The log keeps a separate flag for this case. Skipped risk has no measured online value. The open-loop evaluation still computes every available forecast.

### A close decision on East 010

[Inspect the second push](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=east-10&push=2&term=base#trials). In this pool, plan 1 advanced the target and plan 3 moved the red neighbor. The original cost favored plan 1 by 0.69 mm. The learned outcome and return terms also favored the target. The predicted clearance cost of 1.40 mm on the target queue shifted the combined preference to plan 3 by just 0.023 mm. The open-space reserve term made the difference in this comparison. The measured placement missed by 25.19 mm with a peak drift of 17.78 mm.

![East 010, second contact and cost breakdown](../reference/tandem/second-push.png)

The [decision evidence](../reference/tandem/second-push.json) uses zero-based plan indices in the source log. Candidate queues can share a first command. Only the selected queue supplies the online forecast attributed to that execution. Changes to later commands alone do not count as a change of the immediate action.

### Active controls

| Intervention | What changes relative to V100 |
|---|---|
| `nosecond` | Use original ranking on push two. Keep all later V100 decisions. |
| `nojoint` | Remove $G$, $D$ and the learned joint cost. |
| `noworld` | Remove the V98 angular correction cost and risk fee. |
| `nolearn` | Remove only the new second-push return fee. Keep the joint head and late V96 heads. |

The website can rescore the saved candidates in place. Separate physical ablations run each policy on all 12 ablation starts with its own observations and later commands. A fixed-pool comparison cannot predict the entire execution after an action changes.

## Automatic promotion

The [frozen controls](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/e32c71ccddae5764a4c13144bb1fa816bda07da7) keep the [V96 thresholds](../lateral_lab/criteria.py). Both policies passed seven of 12 familiar-shape qualification layouts. V46 breached twice and V100 once. Planning P95 was 88.68 ms for V46 and 85.39 ms for V100. The [gate](../reference/tandem/gate/results.json) required at least six passes and no loss to V46.

The [independent panel](../tandem_lab/robot.py) has 27 new starts in each family, with four previously unseen target shapes up to rotations and reflections. Low and High use friction 0.249 and 0.449. West and East use 0.329 and 0.399, with approaches rotated by −0.15 and +0.15 radians. Shape and friction change together. These families do not isolate the effect of any one property.

The [promotion review](../tandem_lab/promotion.py) also requires at least 76 of 108 successes and a strict improvement over V46. On each panel, the candidate needs no extra drift breaches and planning P95 below 100 ms. The final training round must survive the retention check. Stable rotation requires at least 30 complete four-step windows with an upper 95% confidence limit for mean error below 10°. The [launcher](../tandem_deploy.py) recomputes the [selection record](../reference/tandem/promotion.json) and falls back to V46 on a failed check or missing evidence.

## Reproduction

For the lightweight recount, download the [portable review](../examples/v100-review.zip) and run `python -S examples/v100-review.zip --csv pairs.csv` with Python 3.10 or newer. It covers 216 primary runs and 60 ablations. The qualification panel and physical restarts are separate. For sensor-level verification, use the [native verifier](../CONTRIBUTING.md), [Isaac Sim setup](PANDA.md) and the historical recordings through V96. Start at the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/tandem'
python -m unittest discover -s tests -p 'test_tandem*.py'
python -m tandem_lab.explore_audit
python -m tandem_lab.train
python -m tandem_lab.spin_windows
python -m tandem_lab.spin_fit
python -m tandem_lab.promotion --gate
python -m tandem_lab.score $root
python -m tandem_lab.score_replay $root --workers 1
python -m tandem_lab.score_rollout $root
python -m tandem_lab.score_report $root
python -m tandem_lab.learn_audit $root
python -m tandem_lab.spin_audit
python -m tandem_lab.fork
python -m tandem_lab.promotion
```

Use a separate checkout with the historical data present and an empty V100 destination for fresh captures. Keep the thread and root variables above. Adjust the local simulator path. Each recording command requires a new directory. Stop on a failed verification before starting the next stage. Camera, physics and timing results can vary.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = "$root/learning/weights.npz"
$families = 'low','high','west','east'
foreach ($s in $families) {
    & $sim -B -u tandem_explore.py --out "$root/explore/$s" --split $s --model reference/lateral/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Exploration failed for $s" }
}
python -m tandem_lab.explore_audit --publish
python -m tandem_lab.train --publish
python -m tandem_lab.spin_windows --publish
python -m tandem_lab.spin_fit --publish
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in $families) {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u tandem_franka.py $block --out "$root/$block/$s" --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $s" }
    }
    if ($block -eq 'gate') { python -m tandem_lab.promotion --gate --publish }
}
foreach ($s in $families) {
    & $sim -B -u tandem_fork.py --out "$root/forks/$s" --split $s --model $model --renders 6
    if ($LASTEXITCODE) { throw "Restart failed for $s" }
}
python -m tandem_lab.score $root --publish
python -m tandem_lab.score_replay $root --workers 1 --publish
python -m tandem_lab.score_rollout $root --publish
python -m tandem_lab.score_report $root
python -m tandem_lab.score_figure $root
python -m tandem_lab.learn_audit $root --publish
python -m tandem_lab.spin_audit --publish --figure "$root/uncertainty.png"
python -m tandem_lab.fork --publish
python -m tandem_lab.promotion --publish
python tandem_deploy.py --sim $sim --split low --out runs/selected100
```

The last command verifies the selected policy on one qualification layout outside the headline study. The [film guide](TANDEM_VIDEO.md) and [website instructions](WEBSITE.md#v100-evidence) cover media production and interactive export.
