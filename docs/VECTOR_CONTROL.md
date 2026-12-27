# V101–V104 · Can Franka learn where to push?

[Interactive trials](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html) · [Results](VECTOR_RESULTS.md) · [Generator](VECTOR_LEARNING.md) · [Rotation](VECTOR_WORLD.md) · [Films](VECTOR_VIDEO.md) · [Reproduction](#reproduction)

After a common probing stroke the robot has up to four actions left. Moving a neighbor can clear the approach, but the neighbor must remain within 20 mm of its initial position throughout. A pass also requires a final target error of at most 10 mm. The goal in V104 is to test whether the robot can learn new contact locations and directions from real simulator outcomes and use them within a 100 ms planning budget.

| Stage | Signal | Decision |
|---|---|---|
| [V101](../vector_lab/explore.py) | Uncertainty in post-probe outcomes, alternative contact geometry | Select physical branch experiments, then learn a conditional distribution of contacts |
| [V102](../vector_lab/spin.py) | Impulse history, geometry, possible signs of angular momentum | Combine two spin forecasts and charge a bounded cost for orientation risk |
| [V103](../vector_lab/train.py) | Measured returns from restored branches and historical executions | Update a six-component contact policy with replay and a retention check |
| [V104](../vector_lab/planner.py) | Fresh RGB-D poses, inferred material, candidate paths | Screen on the GPU, verify physical queues, issue one command and observe again |

The action generator runs only at push two. The V94 directional generator remains available later. The learned command can target the yellow object or its nearest neighbor to the goal. Every proposal must pass the existing descent and swept-paddle geometry checks. The full planner uses the V100 joint, long-term return and drift costs. The incumbent uses the unchanged V46 procedure. Both can request 7.5 or 15 Hz visual correction. The two controllers run separately from matched initial conditions.

## Physical restarts

The [exploration schedule](../vector_lab/explore.py) examines starts 0–21 of each V100 family, excluding previously chosen V100 follow-up IDs. It considers feasible queues with a distinct first stroke. The utility favors uncertain predicted success, disagreement, spatial separation and switching objects. A cost penalty discourages inferior alternatives. Selection uses archived predictions before the disputed command. The complete 24-pair schedule and both continuations are checked against their V100 sources.

The [restoration routine](../budget_lab/branch_arm.py) uses simulator state to reconstruct the post-probe scene, including body velocities and Franka joint state. Both branches get a new image. Only the second push is forced. V100 handles subsequent replanning. Execution order alternates. The [audit](../reference/vector/explore/results.json) found 9/24 passes and 7 drift breaches on repeats versus 14/24 and 4 breaches on alternatives. Alternatives gained eight and lost three. Repeating the original command changed six archived verdicts. The largest final body discrepancy on repeat was 48.91 mm. Restarting does not restore all physics caches, and later images and commands can differ.

For the held-out [follow-ups](../vector_lab/fork.py), three starts per family are chosen from V104 without looking at final success. Priority goes to an admissible contrast between a generated stroke and a conventional one. A different body is preferred among the remaining alternatives. Both continuations replan under V104. These comparisons are excluded from training, the 108-pair totals and the promotion criteria. Because the sample deliberately targets alternatives, it cannot estimate an average treatment effect over arbitrary layouts.

All 12 [held-out contrasts](../reference/vector/branch_policy.json) matched a learned stroke against a conventional one. Each source passed six times. Four starts changed verdict, two favoring each source. The nominal choice retained its archived verdict on all 12 repeats. Their [final positions](../reference/vector/forks/results.json) could still differ by up to 27.36 mm. A learned contact can offer a useful alternative, but this panel does not establish that preferring it improves the joint pass rate.

## What the GPU predicts

The [batched screen](../vector_lab/sweep.py) computes travel from the first intersection of the paddle with the scanned footprint. Five response gains cover 0.78 to 1.12. Under each gain the estimated friction and signed lever arm split motion into translation and yaw. A closest-approach calculation approximates transfer to passive bodies along the stroke. The ranking combines predicted goal miss, neighbor motion, drift above a 14 mm reserve and rotation. It weights the mean loss by 0.75 and the worst lane by 0.25.

This planar approximation only ranks candidates. The [six-degree-of-freedom solver](../fidelity_lab/contact.cpp) still advances each retained root and rechecks shortlisted sequences under five material settings. A full-sequence drift forecast over 20 mm disqualifies that queue. Physical drift is measured separately at 240 Hz. Searches may stop without an admissible command.

For repeatability the screen quantizes distances to 0.01 mm. It admits up to 28 roots plus eight when the best eight predictions show a median goal-error spread of at least 18 mm or a maximum estimated overlap above 3.5 mm. A one-step finish adds eight more. Reserved slots preserve exploratory strokes, lateral strokes, neighbor moves and widely spaced original candidates. The deterministic budget limits work without using elapsed time to choose the next command. If a feasible queue already exists after three levels, adaptive search omits the fourth. The clock covers the synchronized GPU readback, solver and decision, including failed planning calls. It excludes camera acquisition, arm motion, loading and warm-up. The 100 ms target applies to P95.

## Test design

The [independent schedule](../vector_lab/robot.py) uses fresh resets of familiar shapes in new combinations. Each family has 27 paired layouts. Target mass spans 0.132–0.318 kg. Shape, friction and scene vary together, so a difference between families cannot be attributed to friction alone.

| Family | Shape IDs, target first | Target friction | Lane rotation |
|---|---|---:|---:|
| Low | 103, 4, 10 | 0.228 | 0 |
| High | 107, 9, 54 | 0.448 | 0 |
| West | 100, 11, 2 | 0.308 | −0.13 rad |
| East | 105, 2, 4 | 0.388 | +0.13 rad |

The primary comparison uses the same 108 starts for V46 and V104. An additional 12 layouts each run five policies. The `nogen` control removes learned proposals, `norl` removes the paired-return gradient from generator training, `noworld` removes the angular risk cost and `fixed` uses 40 roots and permits all four levels. Removing the paired gradient retains execution-weighted training. Each ablation runs physically. The website also offers rescoring at fixed candidate pools, which cannot measure the effect of adding new candidates.

## Automatic promotion

The 12 [qualification layouts](../reference/vector/gate/results.json) used the familiar V100 scene definitions on separate resets. V46 passed seven and V104 passed six. Both had two breaches. P95 fell from 113.42 to 76.14 ms. This gap in passes already vetoed promotion. The primary comparison continued with the same model weights, planner and controller settings. In the ablation panel the fixed-budget policy retains the same adaptive camera logic as the other policies.

The [existing thresholds](../lateral_lab/criteria.py) require at least six passes on 12 separate qualification layouts with no loss to V46. On the 108-pair panel, V104 must pass at least 76 and beat V46. Neither panel allows additional drift breaches or P95 of 100 ms or more. The final training round must pass retention. Rotation needs at least 30 four-step windows and an upper 95% confidence limit below 10° for the mean SO(3) error. The [launcher](../vector_deploy.py) rechecks evidence and uses V46 on a veto or missing evidence.

## Reproduction

For the lightweight recount, download the [portable review](../examples/v104-review.zip) and run `python -S examples/v104-review.zip --csv pairs.csv` with Python 3.10 or newer. It covers 216 primary runs and 60 ablations. The qualification panel and physical restarts are separate. For sensor-level verification, use the [native verifier](../CONTRIBUTING.md), [Isaac Sim setup](PANDA.md) and the historical recordings through V100. The CUDA screen records the device used in each decision. Use a CUDA build of PyTorch to replay CUDA traces exactly. Start at the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/vector'
python -m unittest discover -s tests -p 'test_vector*.py'
python -m vector_lab.explore
python -m vector_lab.train
python -m vector_lab.spin_windows
python -m vector_lab.spin_fit
python -m vector_lab.promotion --gate
python -m vector_lab.score $root
python -m vector_lab.score_replay $root --workers 1
python -m vector_lab.score_rollout $root
python -m vector_lab.score_report $root
python -m vector_lab.learn_audit $root
python -m vector_lab.spin_audit
python -m vector_lab.fork
python -m vector_lab.learn_audit $root --forks
python -m vector_lab.promotion
```

Use a separate checkout with the historical data present and an empty V104 destination for fresh captures. Keep the thread and root variables above. Adjust the local simulator path. Each recording command requires a new directory. Stop on a failed verification before starting the next stage. Camera, physics and timing results can vary.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = "$root/learning/weights.npz"
$families = 'low','high','west','east'
foreach ($s in $families) {
    & $sim -B -u vector_explore.py --out "$root/explore/$s" --split $s --model reference/tandem/learning/weights.npz --renders 6
    if ($LASTEXITCODE) { throw "Exploration failed for $s" }
}
python -m vector_lab.explore --publish
python -m vector_lab.train --publish
python -m vector_lab.spin_windows --publish
python -m vector_lab.spin_fit --publish
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in $families) {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u vector_franka.py $block --out "$root/$block/$s" --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Capture failed for $block $s" }
    }
    if ($block -eq 'gate') { python -m vector_lab.promotion --gate --publish }
}
foreach ($s in $families) {
    & $sim -B -u vector_fork.py --out "$root/forks/$s" --split $s --model $model --renders 6
    if ($LASTEXITCODE) { throw "Restart failed for $s" }
}
python -m vector_lab.score $root --publish
python -m vector_lab.score_replay $root --workers 1 --publish
python -m vector_lab.score_rollout $root --publish
python -m vector_lab.score_report $root
python -m vector_lab.score_figure $root
python -m vector_lab.learn_audit $root --publish
python -m vector_lab.spin_audit --publish --figure "$root/uncertainty.png" --refresh-figure "$root/refresh.png"
python -m vector_lab.fork --publish
python -m vector_lab.learn_audit $root --forks --publish
python -m vector_lab.promotion --publish
python vector_deploy.py --sim $sim --split low --out runs/selected104
```

The last command verifies the selected policy on one qualification layout outside the headline study. The [film guide](VECTOR_VIDEO.md) and [website instructions](WEBSITE.md#v104-evidence) cover media production and interactive export.
