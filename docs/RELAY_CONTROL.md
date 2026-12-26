# V89–V92 · Can push four leave a reachable finish?

[Decision explorer](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#trials) · [Results](RELAY_RESULTS.md) · [Spin dynamics](RELAY_WORLD.md) · [Learning](RELAY_LEARNING.md) · [Films](RELAY_VIDEO.md) · [Reproduction](#reproduction)

After the probe, a robot has four pushes left. In [V88](RECOVERY_RESULTS.md), 49 trials reached the final decision within the drift limit but outside the goal. All 49 issued a fifth push. Just ten passed. Nine of the 49 had at least one plan predicted to reach the goal and all nine passed. This suggested learning how a fourth push changes the prospects of the fifth.

The [V92 controller](../relay_lab/planner.py) shares the V46 probe, search, contact solver and visual servo with the incumbent. It changes how verified commands are ranked. Only a search that cannot produce an action can trigger a second search. All ranking and retry time is inside the planner timer. Sensing and robot motion remain outside it.

## V89 · Contact and consequences

Physical contact is common. A large displacement is less common. At 240 Hz, the label for contact is a pairwise normal impulse above $10^{-7}$ N·s between any two objects during push two. Paddle impulses are separate. The drift label is the maximum XY displacement of either neighbor from its reset, including all phases of the second push. Exceeding 20 mm at any time fails the task, even if the object returns.

The [model](../relay_lab/risk.py) uses [17 pre-dispatch features](../recovery_lab/safety.py), including a bias term, and ten products. These features use measured RGB-D geometry and probe response, inferred properties, candidate commands and the solver's five material hypotheses. Let $c$ be estimated contact probability. Conditional on the absence or presence of contact, two logistic heads predict breach probabilities $p_0,p_1$ and two ridge fits predict peak drift $d_0,d_1$ in mm. We mix the two conditional estimates.

$$
p=(1-c)p_0+cp_1,\qquad d=(1-c)d_0+cd_1.
$$

The estimated drift is bounded to 0–60 mm per head. Before push two the planner adds $\min(5,12p+0.18\max(0,d-11))$ mm. Its score varies continuously. A separate 20% alarm is for reporting only. The log includes model outputs on later proposals for inspection. They have no risk charge and no validation outside push two.

| Executed second pushes | Actions | Contacts | Breaches | V85 Brier | V89 Brier | V89 peak MAE |
|---|---:|---:|---:|---:|---:|---:|
| V60–V84 fit | 1,490 | 1,099 | 104 | 0.05678 | 0.05665 | 3.34 mm |
| V88 diagnostic holdout | 210 | 136 | 11 | 0.04809 | 0.04780 | 3.31 mm |

The [held-out log](../reference/relay/risk/fit.json) shows that V89 flagged seven commands, caught one breach and missed ten. V85 missed all eleven. These estimates describe executed actions. Alternative plans have no measured outcome unless replayed. The no-contact branch had only two positive labels during fitting, so its conditional risk has particularly little evidence.

## V90–V92 · What changes a command?

1. V46 generates and reviews contact sequences. Its hard veto rejects any finalist whose predicted peak across the five hypotheses exceeds 20 mm. This physical check is necessary but imperfect.
2. [V90](RELAY_WORLD.md) forecasts orientation and position using the response-adjusted nominal path. When more than one feasible plan remains, the planner applies 24% of the [swept-edge cost](../bound_lab/planner.py) and clips the adjustment to ±1.5 mm. The physical path remains the servo reference. The bound limits the effect of the V90 regression observed on historical four-step forecasts.
3. [V91 and V92](RELAY_LEARNING.md) use the handoff estimate at push four and an execution-return score at pushes four and five. The two terms are centered over feasible proposals. They can shift a cost by at most 3 and 4 mm respectively.
4. The cheapest feasible plan wins. If the selected object changes, the controller updates the target impulse history, neighbor move count and warm start. The arm executes only the first command, with RGB-D correction at 7.5 or 15 Hz on selected target pushes. The next planner call starts from a new observation.
5. If V46 finds no admissible contact or no verified plan, the [retry grid](../recovery_lab/retry.py) samples short and oblique strokes. Up to 20 target contacts enter the search, which reviews up to four finalists under all five hypotheses. The same physical veto applies. The extra search consumes time but does not grant an extra push. Reaching the goal or observing excessive drift still stops the arm.

For each selected queue, inspect `plans[k].horizon.relay` in the [decision logs](../reference/relay/paired/). Its `prior` index is the original cost winner and `horizon.selected` is the executed choice. Reordering can change only the continuation while leaving the first command unchanged. Removing a term on the saved pool cannot predict downstream outcomes. There are 12 separate ablation layouts with six physical executions per layout, including a policy with retries disabled.

## Did the ranking explain the gains?

The [primary action audit](../reference/relay/forks/results.json) groups each V92 rollout by whether a normal search selected a different first command from the original optimizer on that same pool, and whether a retry actually dispatched a command.

| V92 actions | Layouts | V46 passes | V92 passes | V92 alone passed | V46 alone passed |
|---|---:|---:|---:|---:|---:|
| Neither change | 83 | 59 | 55 | 6 | 10 |
| Different first command | 21 | 14 | 12 | 0 | 2 |
| Retry dispatched | 3 | 0 | 0 | 0 | 0 |
| Both changes | 1 | 0 | 0 | 0 | 0 |

All six gains occurred without either direct change. Matching layouts does not guarantee identical sensor readings or commands across two physical runs. Even within one run, two queues can share a first command but differ in the next warm start. These groups depend on the executed trajectory. Their rates cannot isolate the effect of the new scores. This is why the [West 011 film](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?film=action#film) illustrates an outcome, without establishing that a learned score caused it.

## Restoring a decision

The [follow-up](../relay_lab/fork.py) uses only V92 searches where the first command changed. Extra retry pools are excluded. Per family, choose the first unused layout at each stage in order of pushes four, five, two, three. A stage can be absent. Selection uses candidate costs and commands. This is a post hoc diagnostic designed after the first low-friction examples were observed.

Restore the measured poses and velocities of all three bodies plus arm joint positions and finite-difference velocities immediately before the decision. Repeat the V92 command in one arm and force the original cost winner in the other. These are both V92 continuations. Either can receive fresh servo feedback, stop or replan with the remaining budget. We alternate execution order. The [paired audit](../reference/relay/forks/results.json) checks the raw prefix, restore tolerances, RGB-D decisions, hand signals and servo corrections. It compares the two new continuations with each other. The repeated command may diverge from its primary recording. Keep this diagnostic separate from the 108 primary pairs, the ablations and the promotion decision.

For a second diagnostic we restore every late decision where reverting both learned heads to their seed weights changes the first command. The [checkpoint audit](../relay_lab/policy_audit.py) recomputes both choices on the saved pool. Only one action uses the older choice. The rest of both executions use V92. These pairs have distinct recording names (`updated` and `seed`) and a separate results array. They can overlap the original restarts.

### What changed after the restart?

Across [14 restarts](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html#forks) the two continuations executed 48 new pushes over 29,875 physics ticks, with 125 servo observations and 35 later planner calls. The arms and rigid bodies agreed at the intervention tick. Resuming from a snapshot does not reproduce all solver history. Even when repeating the V92 action, the largest final body position difference from the original run was 15.90 mm. In East 005 the original run failed and both restarts passed. This was the only change in verdict between an original run and its V92 repeat.

| Comparison | New pick | Other pick | Cases with a different verdict |
|---|---:|---:|---:|
| V92 against the original cost winner | 8/14 | 8/14 | 0 |
| Subset where removing rotation alone selects the same alternative queue | 7/10 | 7/10 | 0 |
| Updated weights against seed weights | 1/2 | 1/2 | 0 |

Nine of the 14 V92 choices ended closer to the goal. One exceeded the displacement limit compared with two alternatives. In [High 010](https://lhappycureall.github.io/physical-ai-simulation-lab/relay.html?layout=high-10&push=2&term=norisk#trials), the alternative hit 4.37 mm but moved a neighbor 33.05 mm. V92 limited drift to 9.99 mm yet missed the goal at 10.77 mm. The ten-case subset uses the `noworld` and `base` winners of the same saved search. Only these ten agreed on the entire alternative queue. It is a subset of the 14 restarts and independent of the 12-layout ablation panel.

| Checkpoint comparison | Updated error / drift | Seed error / drift | Joint result |
|---|---:|---:|---|
| [West 012 · push four](../reference/relay/forks/west/updated-012.json) | 5.66 / 15.08 mm | 5.79 / 15.11 mm | Both passed |
| [East 002 · push five](../reference/relay/forks/east/updated-002.json) | 17.05 / 17.44 mm | 14.52 / 19.07 mm | Both missed |

These are all the cases where the two rounds of training changed a dispatched late command on its recorded pool. They show command changes, with no observed gain in joint success. The small, selected sample and the restart variation preclude a claim of equivalence.

## Automatic promotion

The [frozen rules](../relay_lab/criteria.py) compare both controllers on 12 new starts using familiar shapes. Require at least six successes and no loss to V46. The independent test requires at least 67 successes out of 108, strictly more than the matched V46 total. Both panels require no increase in breaches and all-call planning P95 strictly below 100 ms. The final learning round must be retained. At least 30 completed four-step forecasts must have a pooled mean SO(3) error with upper 95% confidence limit below 10°.

The [launcher](../relay_deploy.py) checks the qualification, checkpoint and report records against the [selection receipt](../reference/relay/promotion.json). A missing receipt or a failed gate keeps V46 active. Deployment here means choosing a controller in the simulation launcher. All demonstrations use a simulated Franka.

## Reproduction

For a quick independent recount, use standard Python 3.10 or newer. Run `python -S examples/v92-review.zip` after downloading the [review archive](../examples/v92-review.zip). Pass `--csv pairs.csv` for a new CSV. Extract the ZIP and open `inspect.html` to inspect layouts. The portable recount covers 216 paired executions and 72 ablations. It excludes qualification, fork trajectories and sensor reconstruction.

For a full audit, use the [native verifier](../CONTRIBUTING.md), [Isaac Sim setup](PANDA.md) and the repository's earlier archives. Run from the repository root. The rotation, action model and diagnostic heads are independently reproducible. The commands below read existing records.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_relay*.py'
python -m relay_lab.risk
python -m relay_lab.windows
python -m relay_lab.fit
python -m relay_lab.momentum --historical
python -m relay_lab.train
python -m relay_lab.promotion --gate
python -m relay_lab.score reference/relay
python -m relay_lab.score_replay reference/relay --workers 1
python -m relay_lab.score_rollout reference/relay
python -m relay_lab.score_report reference/relay
python -m relay_lab.policy_audit reference/relay
python -m relay_lab.momentum
python -m relay_lab.fork
python -m relay_lab.promotion
```

For a fresh reproduction use a separate checkout with existing archives through V88 and no V92 outputs. Add `--publish` once to each of the five training commands from risk through train. Set the local Isaac Sim launcher and run the following from the same checkout.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'reference/relay'
$model = "$root/learning/weights.npz"
foreach ($block in 'gate','paired','ablate') {
    foreach ($s in 'low','high','west','east') {
        $extra = @()
        if ($block -eq 'paired') { $extra += '--studio' }
        & $sim -B -u relay_franka.py $block --out "$root/$block/$s" --split $s --model $model --renders 6 @extra
        if ($LASTEXITCODE) { throw "Failed capture $block $s" }
    }
    if ($block -eq 'gate') { python -m relay_lab.promotion --gate --publish }
}
foreach ($s in 'low','high','west','east') {
    & $sim -B -u relay_fork.py --out "$root/forks/$s" --split $s --model $model --renders 6
    if ($LASTEXITCODE) { throw "Failed restart $s" }
}
python -m relay_lab.score $root --publish
python -m relay_lab.score_replay $root --workers 1 --publish
python -m relay_lab.score_rollout $root --publish
python -m relay_lab.score_report $root
python -m relay_lab.score_figure $root
python -m relay_lab.policy_audit $root --publish
python -m relay_lab.momentum --publish
python -m relay_lab.fork --publish
python -m relay_lab.promotion --publish
python relay_deploy.py --sim $sim --split low --out runs/selected92
```

The final command runs one development layout with the automatically selected policy. It contributes no test data. The [film guide](RELAY_VIDEO.md) covers the camera recordings. See [website maintenance](WEBSITE.md#v92-evidence) for exporting the explorer and portable archive.
