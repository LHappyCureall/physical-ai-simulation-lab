# V57 · Spending a remaining push on the target

[Scheduled interventions](../budget_lab/branch.py) · [Isaac Sim runner](../budget_lab/branch_arm.py) · [Offline audit](../budget_lab/branch_score.py) · [Scores and source hashes](../reference/budget/branches/scores.json) · [Downstream learning](BUDGET_LEARNING.md)

**Every alternative finished the intervention closer to the goal. Only one finished the episode within both limits.** In Low 040, the alternative cut the immediate error by 34.75 mm, then finished 9.43 mm farther from the goal than the repeated original command. A good next push can leave the controller with a poor continuation.

## What was compared

We selected twelve V56 placement failures with no historical neighbor-limit breach. Four came from the [V56 decision audit](TERMINAL_CONTRIBUTION.md). In each of these four, removing just the contact-onset term from the logged feasible costs changes a neighbor push to a target push. Eight more failures had positive final shortfall along the initial target-to-goal direction. This is a deliberately difficult development set. The [V60 evaluation](BUDGET_RESULTS.md) uses separate layouts and target shapes.

In each case the factual run takes the original first command of the selected queue. Its alternative takes the lowest `base_cost_m` target queue with a different first command among the original feasible finalists with predicted peak drift at most 20 mm. Both commands were proposed before either new outcome was known. The archived V56 perception and candidate set determine the choice. Neither run consults the outcome of the other. The schedules for [Low](../reference/budget/branches/low/schedule.json) and [High](../reference/budget/branches/high/schedule.json) fix all 12 pairs, with the first execution alternating between factual and alternative. The initial probe counts as push 1.

Both arms of each pair resume the same archived prefix and execute the intervention in Isaac Sim. Subsequent pushes use the frozen V56 planner, including early stops, through a total budget of five. A queue's later commands are proposals for replanning. A **joint pass** requires a final target XY miss at most 10 mm and each neighbor within 20 mm of its own original reset center at every 240 Hz tick, including the prefix.

## Measurements

Each pair below compares two new physical continuations. Positive immediate gain is the reduction in target XY error after the intervention. Terminal columns show **final target error / largest neighbor displacement** over the entire record, in mm. The first four rows are the contact-onset cases.

| V56 layout | Push | Immediate gain mm | Factual mm | Alternative mm |
|---|---:|---:|---:|---:|
| Low 035 | 4 | 15.96 | 36.62 / 9.88 | 17.17 / 15.82 |
| Low 049 | 4 | 9.73 | 16.41 / 16.07 | 16.26 / 19.18 |
| High 012 | 4 | 16.31 | 11.34 / 16.41 | 11.67 / 18.61 |
| High 032 | 3 | 24.86 | 22.87 / 18.50 | 11.30 / **26.88** |
| Low 021 | 4 | 2.60 | 24.55 / 17.18 | 25.70 / 19.40 |
| Low 025 | 4 | 4.29 | 42.83 / 18.76 | 41.65 / 18.93 |
| Low 036 | 3 | 0.03 | 19.11 / 17.46 | 18.60 / 17.34 |
| Low 040 | 3 | 34.75 | 32.88 / 16.40 | 42.31 / 17.23 |
| High 001 | 4 | 11.34 | 20.34 / **20.63** | 10.69 / 18.30 |
| High 000 | 3 | 20.25 | 24.67 / 19.36 | 14.13 / **27.38** |
| High 008 | 4 | 0.17 | 22.59 / 18.12 | 22.02 / 18.50 |
| High 030 | 3 | 20.36 | 11.40 / 18.38 | **9.05 / 16.05** |

The alternatives finished closer in 9 of 12 pairs. Mean terminal error fell from 23.80 to 20.05 mm. The median paired improvement was only 0.87 mm. Two alternatives improved by at least 3 mm while keeping both neighbors within bounds. Neither of those two met the 10 mm placement criterion. High 030 was the only joint pass, a gain of 2.35 mm. Neighbor breaches increased from one to two. Low 049 is diagnostic only. The [training loader](../budget_lab/train.py) excludes both sides of that case because V56 indices 46 through 53 are reserved for retention. The other eleven pairs supply matched training outcomes.

## Restoring and auditing the fork

For each arm, the runner restores all three recorded rigid transforms and velocities, the nine Panda joint positions and the original goal, material and inertia settings. It reconstructs the controller's move count, indices of target pushes, proposed next command and history of observed transitions and hand impulses. The previous push ends on its archived camera measurement. A fresh RGB-D measurement starts the intervention at the same tick. The adaptive 7.5 or 15 Hz visual servo uses the selected command's own forecast. Subsequent decisions receive fresh observations and impulses. Simulator states supply the restart and scoring data only.

The [records](../reference/budget/branches) contain copied prefix evidence and live suffixes, each with JSON decisions and a compressed NPZ. The fork is at `ticks[fork_index]`. Across 24 suffixes, the robot made 53 new pushes over 32,855 physics ticks, collected 138 in-stroke camera observations and issued 33 further planner calls including stops. The forced choice has no meaningful search latency. The offline audit verifies archived hashes, prefix arrays, joint and tool registration, physical properties, camera poses, servo corrections, impulse histories, commanded actions and subsequent plans. It repeats the geometric screen on the archived and newly observed poses for all 24 interventions.

The paired rigid states and joint positions matched exactly at the restart. Maximum paired tool-position difference was 0.000152 mm. Relative to the archive, the largest restored tool difference was 0.000281 mm. Fresh camera estimates differed between paired arms by up to 0.378 mm and 0.355° across objects.

**Restart uncertainty matters.** The archive lacks the full contact solver state, exact joint velocities and live motor targets. The runner estimates each joint velocity from the preceding 240 Hz difference and sets the motor target to the restored joint position. Across the three bodies, the largest position gap between a factual replay and its historical recording reached 3.61 mm after the same first push and 25.44 mm by the end of closed-loop control. Both comparisons in the table start from a fresh restart. Small observed effects may be due to this variability. A single run per arm cannot isolate it.

## Reproduction

With the [analysis environment](../requirements-world.txt), run these commands from the repository root. Both are CPU-only. The second verifies the saved captures and recomputes the results.

```powershell
python -m unittest discover -s tests -p 'test_budget_branch*.py'
python -m budget_lab.branch_score
```

For a new physical experiment, use the [Isaac Sim installation](PANDA.md) with fresh output paths. The archived runs used Isaac Sim 6.2.0-rc.14 with six renders per observation.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v57-new'
$model = 'reference/terminal/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim -B -u budget_branch.py --out "$root/$split" --split $split --model $model --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
}
python -m budget_lab.branch_score $root --publish
python -m budget_lab.branch_score $root
```

The first scoring command creates a fresh report and refuses to overwrite one. Repeating it without `--publish` verifies hashes and measurements against that report. New physical outcomes may vary.
