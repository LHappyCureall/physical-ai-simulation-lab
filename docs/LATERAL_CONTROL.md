# V93–V96 · Can a side push save the placement?

[Trial explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html#trials) · [Results](LATERAL_RESULTS.md) · [Lateral and return models](LATERAL_LEARNING.md) · [Rotation](LATERAL_WORLD.md) · [Camera replays](LATERAL_VIDEO.md) · [Reproduction](#reproduction)

In [V92](RELAY_RESULTS.md), 20 trials used every push, respected both displacement limits and still missed. Nineteen finished more than 10 mm to the side. In 16 of those 20 trials the target was already more than 10 mm off the goal line after the second push. A useful controller needs to know whether a different direction of contact can reduce that error without displacing either neighbor too far.

## From observation to action

The [simulator](../lateral_franka.py) captures a canonical RGB-D scan of all three shapes. It reconstructs poses at each decision and uses visual feedback during selected target pushes. The feedback runs at 7.5 or 15 Hz. The physics step is 1/240 s. The common V46 planner handles the initial probe and the second push in both arms. Independent camera measurements can still differ.

**V93 estimates the result of a contact.** Let $x_0$ be the observed target center at reset and $g$ its goal. A unit vector $n$ points left of the directed line from $x_0$ to $g$. At the end of push $k$ the signed side error is $e_k=n^T(x_k-g)$. We keep the line fixed across all pushes. Recomputing it from the current target would give zero current error by construction. A [residual model](../lateral_lab/learn.py) estimates the absolute lateral error after each candidate’s first command. The [offline audit](../lateral_lab/score.py) computes the outcome using the physical reset and end of the stroke. A small lateral error can coexist with substantial longitudinal error.

**V94 offers additional contacts.** Starting at push three, the [generator](../lateral_lab/actions.py) activates when absolute lateral error reaches 5 mm. Write the remaining target displacement as $a u+b n$ with $u$ pointing along the reset-to-goal line. Four directions trade lateral correction against longitudinal travel.

| Direction | Along the line | Across the line |
|---|---:|---:|
| Side | 0 | $b$ |
| Shallow diagonal | $0.38a$ | $b$ |
| Steep diagonal | $0.84a$ | $1.12b$ |
| Approach | $a$ | $0.82b$ |

Each direction offers a central stroke, lever arms of ±12 mm, and a shorter central stroke. The estimated friction scales travel by a factor clipped to 0.94–1.10. A [ray test](../reach_lab/contact.py) anchors the approach to the scanned footprint and rejects inaccessible descents, workspace violations and direct paddle strikes on a neighbor. The remaining new contacts join the original proposals. Counts in the logs refer to proposals after screening. A candidate can appear in more than one reviewed sequence.

All actions share the [V46 contact search](../passage_lab/planner.py), including nominal physical rollouts, local refinement, warm starts and five material hypotheses for verification. From push three onward the strategy interface refines three parents on a single-step search versus six in V46. All V96 ablations use the same refinement budget. Any finalist with predicted drift above 20 mm in any hypothesis is ineligible. The displacement limit applies at **every measured physics tick**, including lifting and settling. A false negative in the solver still counts as a failed trial.

**V95 uses uncertainty during ranking.** [Spin forecasts](../lateral_lab/spin.py) start from the latest measured pose and the response-adjusted nominal guide. For multiple feasible choices the planner computes a swept-edge cost, attenuated as the largest predicted angular radius along the queue rises. It adds a charge for the estimated probability of more than 30° of orientation error on the next push. In millimeters the adjustment is

$$
c_{spin}=\operatorname{clip}\left(\frac{0.14 c_{edge}}{1+(r_{max}/20)^2}+1.5p_{30},-1,1\right).
$$

The [decision log](../reference/lateral/paired/) records the first-step radius and probability. The controller skips this cost when only one feasible choice remains. The open-loop audit evaluates all issued post-probe sequences, including those omitted from ranking. It conditions on executed commands and uses no later observations in the forecast.

**V96 learns from measured branch returns.** Two rounds of offline updates combine replay, lateral supervision, Monte Carlo returns and a policy gradient on physically executed branch pairs. The [training report](LATERAL_LEARNING.md) separates training, retention and historical evaluation. A retention check can discard a round. The [planner](../lateral_lab/planner.py) centers lateral and return adjustments over feasible choices and caps their magnitudes at 3 mm and 2 mm. Only the first command executes. The remaining queue can warm-start the next search. The five-push limit includes the initial probe.

## Reading a decision

In [Low 001](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?layout=low-1&push=4&term=base#trials), the signed position error at the end of push two was +32.45 mm. On push four the new generator supplied the selected oblique contact. The absolute error went from 27.19 to 16.36 mm, compared with the 18.01 mm V93 forecast. On push five the new ranking chose plan six instead of plan five. The observed lateral error fell to 1.52 mm. Both V46 and V96 passed this layout.

The [raw log](../reference/lateral/paired/low/full-001.json) uses zero-based indices. For a decision after the probe inspect `plans[k].horizon`, its `finalists`, `selected`, and `lateral.prior`. The latter is the original cost winner on the same reviewed pool. The `side` field denotes the added generator, which includes oblique and near-forward contacts. `noside` removes its proposals and physically reruns the search. The other three ablations independently suppress the lateral, spin or return cost. Subtracting a fee from a saved pool cannot show what would happen after executing the alternative.

## Restoring a decision

The [restart protocol](../lateral_lab/fork.py) selects cases using only decision records. For each family and each of pushes three, four and five, it looks for one state with both a standard and a new directional candidate. It prefers the first unused layout where the new generator supplied the selected action. Otherwise it takes the first unused layout where it supplied a distinct feasible alternative. The second choice is the lowest-cost feasible alternative from the other generator with a different first command. Both are drawn from the same saved pool.

A second contrast reverts the two learned heads to their seed weights while retaining the V95 cost. At each stage it uses the first unused layout in that family where the command changes. The two contrasts may share a layout. Every pair alternates the order of execution across cases or families. The [restoration](../budget_lab/branch_arm.py) sets all three rigid-body states and restores arm joints with velocities estimated from the preceding tick. It takes fresh camera frames, forces just one command, then returns to the complete V96 policy. The restored state cannot reproduce all internal contact-solver history. We report discrepancies in repeated commands separately.

The [restart audit](../reference/lateral/forks/results.json) verifies both raw prefixes, snapshot tolerances, physical properties, candidate choice, regenerated RGB-D decisions and subsequent visual servo corrections. These selected diagnostic continuations contribute no training labels, test successes or promotion evidence for V96.

### Direct branch gradient

After inspecting Low, we added a supplementary comparison. We recomputed rankings using a control checkpoint trained on the same examples with the direct branch gradient suppressed. For each affected layout we selected the earliest disagreement in push order. The records use the prefixes `trained` and `control`. The [branch audit](../reference/lateral/branch_policy.json) compares the predictions to the newly measured alternatives. This exploratory analysis leaves the original sampling rules, controller and promotion criteria unchanged.

### Restart outcomes

Grouping the 12 direction pairs by the source of the forced command gives a different picture from grouping them by the planner’s choice.

| Forced contact | Reduced lateral error | Mean absolute lateral error after the command | Joint passes at the end | Drift breaches |
|---|---:|---:|---:|---:|
| Directional | 11/12 | 9.47 mm | 10/12 | 0 |
| Standard | 9/12 | 11.06 mm | 11/12 | 0 |

The selected command passed 11 times and the alternative passed ten times. Only Low 011 changed the outcome. On its fifth push the [selected standard contact](../reference/lateral/forks/low/factual-011.json) finished 9.40 mm from the goal. The [directional alternative](../reference/lateral/forks/low/alternative-011.json) finished 10.53 mm away. A smaller average sideways miss across this selected sample did not produce more passes.

Repeating the archived choice also changed one verdict. [High 011](../reference/lateral/forks/high/factual-011.json) passed after restoration despite exceeding the drift limit in the [original run](../reference/lateral/paired/high/full-011.json). Across the 12 repeats, the largest differences in object position from the original executions were 8.93 mm after the repeated push and 16.19 mm at the end. The original failure stays in the paired score and the [film](LATERAL_VIDEO.md). These continuations illustrate sensitivity to the reset and subsequent contact dynamics. The [two checkpoint comparisons](LATERAL_LEARNING.md#different-checkpoint-choices) also ended with both continuations passing.

## Automatic promotion

The [frozen rule](../lateral_lab/criteria.py) requires six or more passes on 12 qualification starts and no loss to V46. The independent panel requires more than 70% success, meaning at least 76 of 108, and strictly more than the matched V46 total. On both panels the candidate must keep all-call P95 under 100 ms and avoid any increase in drift breaches. The last training update must survive retention. At least 30 four-step forecasts must have an upper 95% confidence limit for mean SO(3) error below 10°.

Both arms passed 5/12 qualification layouts. V96 recorded two breaches and V46 three. Planning P95 was 89.80 ms for V96 and 83.54 ms for V46. The qualification pass count alone rules out promotion. We kept the candidate frozen for the independent test and all ablations. The [simulation launcher](../lateral_deploy.py) checks the stored [selection record](../reference/lateral/promotion.json) against recomputed results and uses V46 if the record is missing or a criterion fails.

## Reproduction

For an offline recount, download the [portable archive](../examples/v96-review.zip). With Python 3.10 or newer, run `python -S examples/v96-review.zip --csv pairs.csv` and open the extracted `inspect.html`. This covers 216 primary executions and 60 ablations. Qualification, physical restarts and reconstruction from the sensor recordings require the full archive.

For a full verification, use the [native verifier](../CONTRIBUTING.md), [Isaac Sim setup](PANDA.md) and the earlier execution archives. Run from the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$root = 'reference/lateral'
python -m unittest discover -s tests -p 'test_lateral*.py'
python -m lateral_lab.train
python -m lateral_lab.spin_windows
python -m lateral_lab.spin_fit
python -m lateral_lab.promotion --gate
python -m lateral_lab.score $root
python -m lateral_lab.score_replay $root --workers 1
python -m lateral_lab.score_rollout $root
python -m lateral_lab.score_report $root
python -m lateral_lab.learn_audit $root
python -m lateral_lab.spin_audit
python -m lateral_lab.fork
python -m lateral_lab.branch_policy $root
python -m lateral_lab.promotion
```

To capture new trials, use a separate checkout with data through V92 and an empty V96 output location. Set the local Isaac Sim path and the two thread limits above. The following commands build new checkpoints, record fresh measurements and recompute the reports. The camera, physics and timing results can differ on another run.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/lateral'
$model = "$root/learning/weights.npz"
python -m lateral_lab.train --publish
python -m lateral_lab.spin_windows --publish
python -m lateral_lab.spin_fit --publish
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in 'low','high','west','east') {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u lateral_franka.py $block --out "$root/$block/$s" --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Failed capture $block $s" }
    }
    if ($block -eq 'gate') { python -m lateral_lab.promotion --gate --publish }
}
foreach ($s in 'low','high','west','east') {
    & $sim -B -u lateral_fork.py --out "$root/forks/$s" --split $s --model $model --renders 6
    if ($LASTEXITCODE) { throw "Failed restart $s" }
}
python -m lateral_lab.score $root --publish
python -m lateral_lab.score_replay $root --workers 1 --publish
python -m lateral_lab.score_rollout $root --publish
python -m lateral_lab.score_report $root
python -m lateral_lab.score_figure $root
python -m lateral_lab.learn_audit $root --publish
python -m lateral_lab.spin_audit --publish --figure "$root/uncertainty.png"
python -m lateral_lab.fork --publish
python -m lateral_lab.branch_policy $root --publish
python -m lateral_lab.promotion --publish
python lateral_deploy.py --sim $sim --split low --out runs/selected96
```

The last command launches the selected policy on a development layout outside the primary panel. The [film guide](LATERAL_VIDEO.md) and [website instructions](WEBSITE.md#v96-evidence) explain how to make the six videos and export the interactive study.
