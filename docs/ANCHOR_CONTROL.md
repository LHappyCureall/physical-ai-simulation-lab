# V105–V108 · When should Franka fall back?

[Interactive trials](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html) · [Results](ANCHOR_RESULTS.md) · [Learning](ANCHOR_LEARNING.md) · [Angular dynamics](ANCHOR_WORLD.md) · [Films](ANCHOR_VIDEO.md) · [Reproduction](#reproduction)

On 32 [V104 layouts](VECTOR_RESULTS.md), a learned stroke survived the first screen but no verified feasible queue began with it. The robot picked a conventional stroke from a reduced pool. On these starts V104 exceeded the neighbor limit nine times and V46 did so twice. We used that observation to design a test on fresh scenes.

**Question.** When the estimated chance of finding a feasible learned contact falls below 65%, does restoring the full conventional pool help? The answer depends on both the quality of the feasibility estimate and the quality of the alternative motion. We evaluate the controller over 108 independent layout pairs. An additional intervention changes only the second decision on matched post-probe states.

## What changes inside the controller?

1. **V105 estimates feasibility.** After a common probing stroke, a [logistic estimator](../anchor_lab/learn_support.py) uses the RGB-D geometry and estimated friction. Its label is the presence of at least one feasible queue starting with a generated stroke under the historical V104 search procedure. It does not estimate the probability of completing the task.
2. **V106 predicts contact timing.** The [world model](../anchor_lab/spin.py) estimates contact, onset phase and angular transfer. Phase-specific momentum and yaw corrections build on V102's signed hypotheses. The online ranking keeps a bounded angular cost and can omit the forecast when the winning margin is provably large enough. The independent open-loop review computes all available horizons.
3. **V107 updates the proposal policy.** A [conservative value model](../anchor_lab/learn_critic.py) uses measured discounted terminal returns. Cross-fitting, replay and a retention veto constrain the two updates. The actor learns from both the value estimates and the observed branch comparison. The planner still tests the commands in physics.
4. **V108 adjusts search and sensing.** The [controller](../anchor_lab/planner.py) combines the feasibility test with the preceding action's angular risk. A 90% radius of at least 20° or a tail probability of at least 0.15 requests extra work on the next step. An omitted forecast clears the flag. The search gains up to six additional root candidates and one more first-level review. The [servo](../passage_lab/servo.py) requests 15 Hz feedback for target strokes after this warning. The normal rate is 7.5 or 15 Hz depending on proximity and uncertainty.

### Fallback decision

After the probe the generator can propose up to 16 strokes. A [batched CUDA screen](../vector_lab/sweep.py) evaluates five response hypotheses per candidate. If predicted support is below the training-derived cutoff and a conventional candidate exists, the controller excludes the generated strokes and restores **every** conventional root. It retains the V108 costs, depth limits, solver and later feedback. This decision does not switch the entire episode to V46.

In a standard search the cap is 28 plus eight on an uncertain screen, eight on a one-step finish and six when the preceding angular forecast triggers the reserve. The budget is deterministic. The [implicit contact solver](../fidelity_lab/contact.cpp) still checks motion under multiple material settings. A queue with predicted peak drift above 20 mm cannot be issued. The robot executes only the first command and replans from new observations. The clock includes decision overhead and GPU synchronization and excludes image acquisition, motor motion, loading and warm-up.

A withheld proposal has no measured verification label in this run. Treating every omission as a negative label would make the model appear correct by construction. We report calibration on admitted proposals separately. The [shadow search](../anchor_lab/shadow.py) then reconstructs the same RGB-D input and measured probe impulse for every withheld case. It verifies the original decision and reopens the pool. The [audit](../reference/anchor/shadow.json) counts both feasible generated queues and changed commands. It cannot measure how far an object would actually move. The 12 paired restarts below measure that on selected cases.

## Physical restarts

**Learning.** The [V105 schedule](../anchor_lab/explore.py) uses historical V104 layouts 0–21 in each family, excluding the 12 earlier follow-ups. It prioritizes states without any feasible learned queue and favors alternative bodies, different proposal sources and lower predicted drift. It uses no terminal outcomes to choose cases. The 24 [training pairs](../reference/anchor/explore/results.json) included 17 without feasible learned contacts. Repeated choices passed 15 times and alternatives 17 times. Breaches fell from five to three. Three repeated decisions changed the original archived verdict. The largest final body discrepancy on repeat was 44.72 mm. Contact variability, later observations and replanning all affect restored trials.

**Independent test.** The [preparation step](../anchor_lab/fork.py) replays the archived probe observation and its measured hand impulse. It verifies the original plan and searches again with the opposite admission rule. Both plans must issue different commands and pass the standard physics checks. Three contrasts per scene prioritize cases that triggered fallback, then lower support, then layout ID. If a selected case originally kept the learned pool, its alternative forces restoration. The [design](../reference/anchor/forks/design.json) records the full alternate plan in its own candidate pool before Kit replays either branch.

The simulator restores the objects and arm at the end of the probe. Execution order alternates. Only the second command is forced, and subsequent commands use full V108 on each branch's own new observations. The [restoration audit](../reference/anchor/forks/results.json) compares the chosen action with its alternative. The [effects table](../reference/anchor/forks/effects.json) groups the same measurements by whether fallback was enabled. The 12 pairs target decisions with a real action disagreement. They are excluded from training, primary counts and promotion thresholds.

### What did the fallback exclude?

Across the 108 post-probe searches, 57 of the 83 admitted searches had a feasible learned queue. Reopening the 25 withheld searches found another 22. That gives an AUROC of **0.430** and a Brier score of **0.219** against **0.198** for the constant training prevalence. Only three of the 29 searches without a feasible learned queue were flagged. Under this scene shift the classifier ranked feasibility poorly.

| Scene | Restored conventional pool | Feasible learned queue on reopening | Learned queue would win | First command changed |
|---|---:|---:|---:|---:|
| Low | 1 | 1 | 1 | 1 |
| High | 2 | 2 | 0 | 1 |
| West | 11 | 9 | 5 | 8 |
| East | 11 | 10 | 6 | 7 |
| Total | 25 | 22 | 12 | 17 |

A different admission rule can change which conventional strokes reach verification. At [High 010](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=high-10&push=2#trials) the winning command changed even though both searches selected conventional contacts. At [West 022](https://lhappycureall.github.io/physical-ai-simulation-lab/anchor.html?layout=west-22&push=2#trials) reopening produced a learned command where the robot had stopped. That case has no paired execution of the new command and cannot count as a recovered pass.

### Did the robot finish after a different decision?

Of the 12 [matched disagreements](../reference/anchor/forks/effects.json), the restored pool passed six and the open pool seven. Restoration gained two and lost three, with zero breaches against one. On the eight cases in which V108 had actually triggered fallback, restoration passed three and opening passed five. On four other starts the intervention forced a fallback.

The original command passed five times and the opposite choice passed eight times. Those counts mix the two directions of intervention. Repeating the original command changed the archived verdict in four of 12 cases. The largest final difference in body position reached 38.87 mm. These targeted restarts do not establish that disabling fallback would raise the overall pass rate.

## Test design

The [schedule](../anchor_lab/robot.py) checks the new layout streams against V38–V104. Friction and shape change together. Familiar shapes appear in new combinations. Each scene provides 27 paired starts, three qualification starts from the previous scene family and three separate ablation layouts. Both arms receive independent RGB-D observations from matched resets. Target masses span 0.132–0.318 kg.

| Family | Target and neighbor IDs | Friction | Lane rotation |
|---|---|---:|---:|
| Low | 104, 2, 54 | 0.234 | 0 |
| High | 99, 4, 10 | 0.442 | 0 |
| West | 101, 9, 4 | 0.321 | −0.145 rad |
| East | 109, 11, 2 | 0.402 | +0.145 rad |

Each ablation layout runs the full controller and four interventions. `nofallback` always admits the learned pool to screening. `norl` removes the new paired update and preference distillation while retaining replay. `noworld` removes angular ranking and the associated risk signal. `fixed` uses 40 standard roots and no adaptive review reserve but retains the fallback rule and camera feedback. Website rescoring holds the candidate pool fixed and cannot replace these physical experiments.

## Automatic promotion

The [predeclared rules](../lateral_lab/criteria.py) require at least six qualification passes out of 12 with no loss to V46, then at least 76 of 108 independent passes and a strict improvement over V46. Both panels require no additional drift breaches and planning P95 below 100 ms. Passes require final target error at most 10 mm and both neighbors within 20 mm of their own starts at every 240 Hz tick. The last update must pass retention. Stable rotation requires at least 30 four-step windows and an upper 95% confidence limit below 10° for mean SO(3) error. The [launcher](../anchor_deploy.py) checks the [promotion decision](../reference/anchor/promotion.json) and defaults to V46 if evidence is missing or any condition fails.

On the [qualification starts](../reference/anchor/gate/results.json) both policies passed 7 of 12 layouts. V108 recorded two breaches and an 80.50 ms planning P95. V46 recorded four breaches and 121.71 ms. All later tests use the same weights and controller configuration.

## Reproduction

For the lightweight recount, download the [portable review](../examples/v108-review.zip) and run `python -S examples/v108-review.zip --csv pairs.csv` with Python 3.10 or newer. It covers 216 primary runs and 60 ablations. The qualification panel and physical restarts are separate. For sensor-level verification, use the [native verifier](../CONTRIBUTING.md), [Isaac Sim setup](PANDA.md) and the historical recordings through V104. The CUDA screen records the device used in each decision. Use a CUDA build of PyTorch to replay CUDA traces exactly. Start at the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/anchor'
python -m unittest discover -s tests -p 'test_anchor*.py'
python -m anchor_lab.explore
python -m anchor_lab.train
python -m anchor_lab.spin_windows
python -m anchor_lab.spin_fit
python -m anchor_lab.promotion --gate
python -m anchor_lab.score $root
python -m anchor_lab.score_replay $root --workers 1
python -m anchor_lab.score_rollout $root
python -m anchor_lab.score_report $root
python -m anchor_lab.learn_audit $root
python -m anchor_lab.shadow
python -m anchor_lab.spin_audit
python -m anchor_lab.fork
python -m anchor_lab.promotion
```

Use a separate checkout with the historical data present and an empty V108 destination for fresh captures. Keep the thread and root variables above. Adjust the local simulator path. Each recording command requires a new directory. Stop on a failed verification before starting the next stage. Camera, physics and timing results can vary.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = "$root/learning/weights.npz"
$families = 'low','high','west','east'
foreach ($s in $families) {
    & $sim -B -u anchor_explore.py --out "$root/explore/$s" --split $s --model reference/vector/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Exploration failed for $s" }
}
python -m anchor_lab.explore --publish
python -m anchor_lab.train --publish
python -m anchor_lab.spin_windows --publish
python -m anchor_lab.spin_fit --publish
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in $families) {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u anchor_franka.py $block --out "$root/$block/$s" --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $s" }
    }
    if ($block -eq 'gate') { python -m anchor_lab.promotion --gate --publish }
}
python -m anchor_lab.fork --prepare
foreach ($s in $families) {
    & $sim -B -u anchor_fork.py --out "$root/forks/$s" --split $s --model $model --renders 6
    if ($LASTEXITCODE) { throw "Restart failed for $s" }
}
python -m anchor_lab.score $root --publish
python -m anchor_lab.score_replay $root --workers 1 --publish
python -m anchor_lab.score_rollout $root --publish
python -m anchor_lab.score_report $root
python -m anchor_lab.score_figure $root
python -m anchor_lab.learn_audit $root --publish
python -m anchor_lab.shadow --publish
python -m anchor_lab.spin_audit --publish --figure "$root/uncertainty.png" --refresh-figure "$root/refresh.png"
python -m anchor_lab.fork --publish
python -m anchor_lab.promotion --publish
python anchor_deploy.py --sim $sim --split low --out runs/selected108
```

The last command verifies the selected policy on one qualification layout outside the headline study. The [film guide](ANCHOR_VIDEO.md) and [website instructions](WEBSITE.md#v108-evidence) cover media production and interactive export.
