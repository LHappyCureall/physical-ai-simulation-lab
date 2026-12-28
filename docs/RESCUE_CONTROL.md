# V109–V112 · Can Franka recover a stalled push?

[Trials](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html#trials) · [Independent results](RESCUE_RESULTS.md) · [Learning](RESCUE_LEARNING.md) · [Angular dynamics](RESCUE_WORLD.md) · [Films](RESCUE_VIDEO.md) · [Reproduction](#reproduction)

In [V108](ANCHOR_RESULTS.md) the initial plan sometimes left no safe way forward. All eight rejected searches ended short of the goal. The preceding controller also withheld useful options. Of the 25 decisions that suppressed learned contacts, 22 still had a feasible learned plan when we reopened the same search offline.

We changed two decisions. **Keep viable options during search. Try a smaller movement if every plan fails verification.** The five-push budget, 10 mm final goal radius and 20 mm whole-episode neighbor limit stay fixed. The contact solver can underestimate real displacement. Only the 240 Hz simulator trace determines whether the robot passed.

## What the arm does

1. **Measure movement.** A common probe supplies before and after RGB-D observations and a hand impulse. The planner updates physical estimates from completed target contacts. An [angular model](../rescue_lab/spin.py) uses past poses, commands and impulses to estimate signed angular momentum. It predicts the next stroke's momentum profile, orientation and probability of an error above 30°. The simulator supplies evaluation labels only.
2. **Generate options.** For push two the [actor](../rescue_lab/learn.py) proposes up to 16 learned strokes. A CUDA screen evaluates each candidate under five response settings. [V110](RESCUE_LEARNING.md) uses the resulting cost distribution to estimate whether any learned contact can begin a verified plan. A score below the training cutoff of 0.70983 expands the cap by eight, prioritizing missing conventional options. Every previously retained learned stroke stays eligible. The field `vector.fallback` marks this expansion in V112. Its meaning changed from V108.
3. **Verify the contact sequence.** The [planner](../rescue_lab/planner.py) starts with 28 slots, adds eight for an uncertain screen and eight for a one-step finish. A prior rotation warning adds six more slots and an extra first-level verification. The native [implicit contact solver](../fidelity_lab/contact.cpp) assesses finalist queues across five material hypotheses. A predicted peak displacement above 20 mm in any lane rejects the plan.
4. **Try one shorter contact.** If the initial search returned a frontier with no verified queue, [V109](../rescue_lab/planner.py) traces up to 225 approaches toward the target. Fifteen headings, five lateral offsets and three travel settings cover direct and oblique contacts. Forward travel after contact is 4–30 mm. The approach adds up to 23 mm. Descent clearance is at least 4 mm under the estimated geometry. The GPU retains up to 16 diverse strokes for the nominal solver. Up to five finalists receive full verification. A retry consumes the same remaining action budget and can fail. The arm stops on a failed retry or an observed breach. The retry does not override a goal-tolerance stop.
5. **Observe again.** The robot executes only the first action. Even if the cost margin fixes the ranking or only one feasible plan exists, [V111](RESCUE_WORLD.md) evaluates the chosen action. A 90% forecast radius of at least 20° or a tail probability of at least 0.15 raises a warning. During eligible target pushes, a current or preceding warning or a verified retry requests 15 Hz feedback. Other target pushes retain the earlier 7.5 or 15 Hz rule. Each new observation can alter subsequent actions. The push budget includes the initial probe.

## Physical restarts

**Training.** For each family, V109 queries six V108 states from layout indices 0–21, excluding previously tested V108 branches. The [acquisition rule](../rescue_lab/explore.py) values uncertainty near the old feasibility threshold, lower predicted drift and changes of contact body or source. It sees no final outcome. Starting at the restored post-probe pose, the two branches force different verified commands and continue with V108. On the [24 training pairs](../reference/rescue/explore/results.json), the original command passed 18 times and the alternative 17. Breaches were zero and three respectively. Repeating the original decision changed one archived verdict, with a maximum final body discrepancy of 53.30 mm.

**Diagnostic.** The [restart roster](../reference/rescue/restarts/design.json) contains every V108 stop caused by failed verification, including the case with no admissible retry. We reproduced the rejected command search from its camera and hand history. For each allowed retry, Isaac Sim restored the arm, rigid bodies and velocities at the last measured tick. The intervention adds one short contact and keeps the frozen V108 controller for subsequent replanning. It uses only the remaining pushes. The [audit](../reference/rescue/restarts/results.json) checks prefix identity, the new RGB-D frame and every subsequent command. A case without a verified contact retains its recorded stop. This targeted set is diagnostic and excluded from all V112 acceptance counts.

Of eight historical stops, seven admitted a retry. All seven continuations finished closer to the target, and none breached the neighbor limit. Mean distance over all eight fell from 60.64 to 35.72 mm. No trial passed. These contacts helped the robot move again but left more than the remaining action budget could resolve.

**Independent trials.** V112 can retry at each new empty search. [Per-decision records](../reference/rescue/recovery.json) distinguish proposals, issued commands, immediate progress, peak drift and eventual joint success. A layout with several retries is counted only once when measuring task completion. The feedback comparison recomputes the earlier rate rule on the same plan. It cannot estimate what would have happened under different observations.

In the independent panel four primary searches required a retry. All four new commands passed the solver check and immediately reduced target distance. None completed the full task. Three occurred on the fifth and last push, from distances of 29.28–63.40 mm. They closed only 1.17–6.18 mm. The [High 010 replay](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?film=retry#film) shows the largest immediate reduction. That second push closed 26.03 mm. By episode end the target was 3.29 mm from the goal, but peak neighbor drift reached 22.75 mm on a later action. No retry itself caused the first crossing of the 20 mm limit.

The 282 issued post-probe commands all received a rotation forecast. The 127 warnings included 75 after a ranking shortcut and seven with only one feasible option. The new risk and recovery rules raised 69 camera requests from 7.5 to 15 Hz on fixed plans. This count measures sensing decisions, not their causal effect on performance.

## Test design

The [reset schedule](../rescue_lab/robot.py) checks for overlap with earlier evaluations. Four families use new combinations of familiar shapes. Friction, shape and approach direction can change together. A between-family comparison cannot isolate a single material effect. Each family contributes three qualification layouts from the V108 scene family, 27 independent matched starts with V46 and three further layouts for five physical ablations. The weights stay fixed throughout. No test outcomes enter learning.

| Scene | Target and neighbor IDs | Friction | Rotation |
|---|---|---:|---:|
| Low | 107, 2, 54 | 0.241 | 0 |
| High | 100, 4, 9 | 0.451 | 0 |
| West | 103, 10, 2 | 0.314 | −0.155 rad |
| East | 105, 11, 4 | 0.394 | +0.155 rad |

| Mode | What changes in the closed loop |
|---|---|
| `full` | All V112 components |
| `norecovery` | Stop after a failed primary search |
| `nolearn` | Restore V108 proposals and turn off feasibility expansion |
| `norisk` | Remove rotation ranking, chosen-action warnings and their search and feedback effects |
| `fixed` | Set the ordinary cap to 40, remove the prior-risk search reserve and keep the feasibility expansion and camera logic |

The [interactive view](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html#trials) allows rescoring within a fixed verified set. The [physical ablations](../reference/rescue/scores/ablate.json) execute separate trajectories on matched starts. First-contact and later feedback differences can compound.

## Automatic promotion

The [criteria](../lateral_lab/criteria.py) require a retained update, at least six qualification passes without losing to V46 and a strict gain over V46 with at least 76 passes on 108 independent layouts. Both panels require no increase in drift breaches and planning P95 below 100 ms. The clock covers search, retries, solver verification and GPU synchronization. It excludes initialization, camera acquisition and arm motion. Rotation stability requires at least 30 complete four-step windows and an upper 95% confidence limit below 10° for the mean SO(3) error. The [launcher](../rescue_deploy.py) checks the [decision record](../reference/rescue/promotion.json) before selecting the controller.

On the [qualification panel](../reference/rescue/gate/results.json), V112 passed 7 of 12 with three breaches and planning P95 of 73.47 ms. V46 passed four, recorded four breaches and had P95 of 84.80 ms.

## Reproduction

For the lightweight recount, download the [portable review](../examples/v112-review.zip) and run `python -S examples/v112-review.zip --csv pairs.csv` with Python 3.10 or newer. It covers 216 primary runs and 60 ablations. The qualification panel and physical restarts are separate. For sensor-level verification, use the [native verifier](../CONTRIBUTING.md), [Isaac Sim setup](PANDA.md) and the historical recordings through V108. The CUDA screen records the device used in each decision. Use a CUDA build of PyTorch to replay CUDA traces exactly. Start at the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/rescue'
python -m unittest discover -s tests -p 'test_rescue*.py'
python -m rescue_lab.explore
python -m rescue_lab.train
python -m rescue_lab.spin_windows
python -m rescue_lab.spin_fit
python -m rescue_lab.promotion --gate
python -m rescue_lab.score $root
python -m rescue_lab.score_replay $root --workers 1
python -m rescue_lab.score_rollout $root
python -m rescue_lab.score_report $root
python -m rescue_lab.learn_audit $root
python -m rescue_lab.recovery
python -m rescue_lab.spin_audit
python -m rescue_lab.restart
python -m rescue_lab.promotion
```

Use a separate checkout with the historical data present and an empty V112 destination for fresh captures. Keep the thread and root variables above. Adjust the local simulator path. Each recording command requires a new directory. Stop on a failed verification before starting the next stage. Camera, physics and timing results can vary.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = "$root/learning/weights.npz"
$families = 'low','high','west','east'
foreach ($s in $families) {
    & $sim -B -u rescue_explore.py --out "$root/explore/$s" --split $s --model reference/anchor/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Exploration failed for $s" }
}
python -m rescue_lab.explore --publish
python -m rescue_lab.train --publish
python -m rescue_lab.spin_windows --publish
python -m rescue_lab.spin_fit --publish
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in $families) {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u rescue_franka.py $block --out "$root/$block/$s" --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $s" }
    }
    if ($block -eq 'gate') { python -m rescue_lab.promotion --gate --publish }
}
python -m rescue_lab.restart --prepare
foreach ($s in $families) {
    & $sim -B -u rescue_restart.py --out "$root/restarts/$s" --split $s --model reference/anchor/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Restart failed for $s" }
}
python -m rescue_lab.score $root --publish
python -m rescue_lab.score_replay $root --workers 1 --publish
python -m rescue_lab.score_rollout $root --publish
python -m rescue_lab.score_report $root
python -m rescue_lab.score_figure $root
python -m rescue_lab.learn_audit $root --publish
python -m rescue_lab.recovery --publish
python -m rescue_lab.spin_audit --publish --figure "$root/uncertainty.png" --refresh-figure "$root/refresh.png" --momentum-figure "$root/momentum.png"
python -m rescue_lab.restart --publish
python -m rescue_lab.promotion --publish
python rescue_deploy.py --sim $sim --split low --out runs/selected112
```

The last command verifies the selected policy on one qualification layout outside the headline study. The [film guide](RESCUE_VIDEO.md) and [website instructions](WEBSITE.md#v112-evidence) cover media production and interactive export.
