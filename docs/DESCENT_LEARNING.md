# V126 · Learning which early contact to try

[Training runs](../reference/descent/checkpoints/) · [State checks](../reference/descent/checkpoints/audit.json) · [Training log](../reference/descent/learning/training.json) · [Paired study](DESCENT_RESULTS.md)

A different early stroke can make a later push possible. It can also put a neighbor in the way. To measure both outcomes, we returned to 24 historical Franka layouts, tried two different actions from the same measured object state and let the same controller finish each trial.

## How the alternative was chosen

The [selector](../descent_lab/branches.py) considers only layout indices 0 through 21 from the V124 training split in each of four families. It starts from the moment before push two or three. Both commands must have passed V124's physical verifier. At least one planar coordinate of the commanded start or end must differ by 4 mm or more. Neither the 20 mm drift limit nor the 45° tilt threshold may have been crossed before the restart.

Within a candidate set, the selector favors differences in the predicted endpoints, stroke coordinates and expected return. It rewards lower predicted drift, breach probability and tilt score, and penalizes extra planning cost. It can inspect the original run to find difficult starts. It cannot use the return from an alternative before that action has been executed. Ranking prioritizes layouts with a tilt, then early breaches, then other failures. Each family contributes six layouts. Of the 24 selected starts, 14 are at push two and 10 at push three.

The [restart code](../descent_lab/checkpoint.py) installs all three measured object transforms and linear and angular velocities. Franka starts from park with fresh RGB-D measurements. Each continuation keeps the original action budget, initial displacement reference and completed prefix. The `stay` continuation repeats the original first choice and `swap` executes the verified alternative. After that choice, the frozen V124 controller plans again from new measurements. Every simulated tick contributes to peak displacement.

All 24 pairs passed the initial state checks. The maximum position and velocity differences were zero at the stored precision. The maximum orientation difference was 0.00000764°. The physics contact caches and camera observations are fresh, so replaying a command can still change the result. For example, [High 001](GUARD_WORLD.md) originally tipped during the fourth approach. After a restart before push three, both continuations stayed upright and both missed the goal.

## What 48 physical continuations taught us

| Outcome on the 24 training starts | Stay | Swap |
|---|---:|---:|
| Joint passes | 4 | 8 |
| Layouts exceeding the 20 mm drift limit | 6 | 8 |
| Mean discounted return from the branch point | −0.212 | −0.028 |

Swapping the action gained six passes, lost two and left the pass verdict unchanged in 16 cases. These layouts were selected for training. The gain does not estimate the success rate of the new policy.

| V124 origin and branch | Stay error / peak drift | Swap error / peak drift | Interpretation |
|---|---:|---:|---|
| [Low 013](../reference/descent/checkpoints/low/swap-002.json) · push two | 8.15 / 20.78 mm | 3.61 / 15.99 mm | Both reach the goal. The alternative protects the neighbor. |
| [High 000](../reference/descent/checkpoints/high/swap-005.json) · push two | 30.81 / 6.68 mm | 0.65 / 5.23 mm | The alternative leaves a better finish. |
| [West 020](../reference/descent/checkpoints/west/swap-000.json) · push two | 9.03 / 16.66 mm | 4.06 / 22.48 mm | The alternative gets closer and breaks the drift limit. |

The [reward](../budget_lab/train.py) combines progress toward the goal, an action cost and a terminal placement reward with a penalty for excessive neighbor motion. Discounting uses 0.94 per action. In 15 pairs the absolute return difference exceeded 0.10.

## A bounded update to the V124 contact cost

The [loader](../descent_lab/learn_data.py) checks 3,456 earlier episodes, the 40 previous V122 matched pairs, 216 V124 episodes and 24 new pairs. For each matched pair, the original label for the branched action is replaced by the two new measured outcomes. Other actions retain their own observed outcomes. Both alternatives use the original pre-command camera geometry and forecasts. The replay buffer contains 6,839 second and third pushes, with 5,590 for fitting, 498 for retention and 751 for a historical diagnostic. Within every family indices 22 and 23 test retention. Indices 24 through 26 remain withheld. The V128 qualification, paired and ablation layouts are separate.

The [critic](../descent_lab/learn_train.py) starts from V124 weights and takes 180 Adam steps. Each batch draws 24 recent actions, 60 older actions and 12 older breach events. Importance weights account for the extra draws from earlier breaches. The critic estimates the probability of crossing the drift limit, the largest drift during this action and the discounted return over the remaining actions. It keeps V124's calibration maps. The update must limit increases in Brier score, peak error and return RMSE to 0.004, 0.20 mm and 0.020 on both the older and combined retention sets.

For the policy update, the 24 new pairs arrive in three batches of eight. Every round retains all 40 earlier pairs and the previously seen new pairs. The newest batch and pairs with an absolute return gap above 0.10 each receive an extra presentation. The actor takes 96 gradient steps per round.

For a pair, let \(G_i\) be the measured discounted return and \(c_i\) the updated early cost in millimeters. The actor maximizes the exact two-action expectation

\[
  \sum_{i=1}^2 G_i \frac{\exp(-c_i / 4)}{\sum_{j=1}^2 \exp(-c_j / 4)}.
\]

The gradient passes through the original ±16 mm early cost bound and a second bound limiting change from the parent to ±4 mm. The [online update](../descent_lab/learn.py) adds this bounded difference only to physically verified early proposals. It leaves the original servo alarms in place. The planner then applies the sweep, tilt and angular costs, rejects blocked candidates and checks the chosen approach visually. The `nolearn` ablation sets the extra cost to zero.

Each actor round checks expected return on prior pairs and on all previously seen pairs, allowing up to 0.01 degradation. It also caps the mean absolute cost change at 1.75 mm on retention actions. Both actor and critic can reduce the update to one half, one quarter or one eighth, or revert it. All four updates passed at full strength. The final mean absolute change on retention was 1.18 mm.

## What changed after training?

On the 24 new training pairs, the two-action expected return rose from −0.202 to −0.171 during the actor updates. Both numbers use the updated critic. Greedy selection by the early cost alone identified six of the 15 higher-return actions on clear pairs, up from five. On the 40 earlier pairs it identified 15 of 21 before and after the update. Real MPC also considers the other candidates and later constraints.

| Diagnostic on 751 withheld historical actions | V124 | Updated critic |
|---|---:|---:|
| Brier score for limit crossings | 0.06489 | 0.06434 |
| Peak drift mean absolute error | 3.06 mm | 3.16 mm |
| Discounted return RMSE | 0.7020 | 0.6963 |

The small improvement in the return estimate came with a larger peak drift error. Exactly three breaches occurred among the 42 most recent withheld actions. Applying the old warning rule to either set of estimates missed all three.

## Independent action ranking

The [independent audit](../descent_lab/learn_audit.py) recalculates the parent and updated forecasts for every feasible early candidate in the V128 paired arm. It also evaluates the updated critic with the frozen parent actor. The ranking comparisons keep the candidate list, physical admissibility, sweep checks, tilt veto and angular costs fixed. They compare the selected approach **before** the camera check. An unexecuted command has no measured return in that trial.

The [reconstructed rankings](../reference/descent/learned.json) cover 740 feasible candidates across 203 second and third pushes. The absolute cost change averaged 1.10 mm and reached the ±4 mm limit twice. All 203 decisions produced a proposal.

| Stage | Issued | Different command without update | Different command with previous actor | Visual replacements |
|---|---:|---:|---:|---:|
| Push two | 108 | 2 | 2 | 1 |
| Push three | 95 | 4 | 5 | 1 |

All six proposals that differed under removal of the full update were executed. V128 passed those six layouts, Low 022, High 000 and 011, and West 016, 018 and 026. Restoring only the previous actor also changes High 008. These sets can differ because the updated critic can offset the actor's preference. The two visual replacements occurred on separate layouts, Low 021 and East 003.

Among the 203 executed strokes, 13 crossed the drift limit. On those same commands the Brier score increased from 0.05579 to 0.05622 and the mean absolute peak error rose from 2.93 to 3.02 mm. The historical improvement in breach prediction did not carry over to these trials. See the [physical ablations](DESCENT_RESULTS.md) for measured results of running the controller without the extra learning term on separate starts.

## Reproduction

Use the CPU Python environment in the [contributing guide](../CONTRIBUTING.md). From the repository root, run these commands to verify the published checkpoints, retrain from the stored executions, compare the weights and replay the independent decisions.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_descent_learn.py'
python -B -m descent_lab.checkpoint
python -B -m descent_lab.learn_train
python -B -m descent_lab.learn_audit
```

For a fresh 48-run intervention panel, use an unused output location and the same simulator build. The training scripts above verify the archived inputs.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u descent_franka.py checkpoints --out "runs/branches128/$split" --split $split --model $model --renders 6 --count 6
    if ($LASTEXITCODE) { throw "Checkpoint replay failed for $split" }
}
```
