# V65 · Can changing push four rescue a failed placement?

[Selection](../fork_lab/branch.py) · [Physical replay](../budget_lab/branch_arm.py) · [Verification](../fork_lab/branch_score.py) · [Scores](../reference/fork/branches/scores.json) · [Returns](../reference/fork/branches/returns.json)

**Neither intervention passed on any of the 13 selected layouts.** Each had three neighbor breaches. Changing the fourth command reduced final error in six cases and reduced mean error from 23.20 to 22.58 mm. The median pair lost 1.10 mm. Choosing a different command from the existing finalists left every target outside the 10 mm goal.

## How the experiment works

We considered the [V64 full controller](CLEARANCE_RESULTS.md) on cases 000–021 of each family. Cases 022–026 remain reserved for retention checks. A source must have executed a fourth command, finished outside 10 mm and stayed inside the 20 mm neighbor limit over the entire archived episode. It must also have offered another feasible fourth command with projected peak displacement at most 20 mm. High 003 lacked such an alternative. All 13 eligible development layouts entered the experiment. They add no independent test layouts.

Each new execution starts just before push four. The [runner](../budget_lab/branch_arm.py) restores the three rigid poses and velocities, nine joint positions and a finite-difference estimate of joint velocities. It observes the scene again with RGB-D. The original sensor history and the archived fourth-push candidate pool are shared. Each branch then gets its own live servo feedback.

* **Repeat** executes the archived fourth command again.
* **Alternative** chooses the highest predicted reach probability among feasible finalists with a different first command. Ties favor higher predicted return, lower total cost and then lower candidate index. This criterion gives the highest score among the alternatives even when every score is low. High 011 and East 011 offered only neighbor moves as distinct alternatives.

Execution order alternates within each family. The frozen V64 controller replans from the new observation and measured impulse for push five. Both High 017 branches stopped after push four. The repeat detected a drift breach and the alternative found no verified continuation. These stops remain in the results. The archive prefix counts toward the drift limit. Only fresh suffixes count toward the 50 new pushes, 30,982 physics ticks, 138 visual updates and 26 replans.

## What changed after the fourth push?

Each triple gives **target error after push four / final target error / maximum neighbor displacement**, all in mm. The last column subtracts the repeat's discounted return from the alternative's. The [reward function](../budget_lab/train.py) uses progress, a stroke cost, terminal success or miss, and a penalty for violating the neighbor limit. Discounting starts at the fourth command with factor 0.94.

| V64 source | Repeat | Alternative | Return change |
|---|---:|---:|---:|
| Low 003 | 24.51 / 13.40 / 18.51 | 23.80 / 16.24 / 17.71 | −0.029 |
| Low 004 | 18.60 / 18.17 / 17.78 | 22.81 / 19.78 / 16.54 | −0.017 |
| Low 011 | 36.64 / 36.79 / 6.01 | 28.12 / 22.73 / 4.41 | +0.147 |
| Low 013 | 32.72 / 24.00 / 1.46 | 38.25 / 22.06 / 0.47 | +0.019 |
| High 011 | 25.46 / 25.52 / 17.55 | 35.10 / 28.98 / 15.87 | −0.037 |
| High 017 | 23.74 / 23.74 / 20.18 | 31.53 / 31.53 / 15.13 | +0.464 |
| West 004 | 22.10 / 21.77 / 17.64 | 20.21 / 19.91 / 19.00 | +0.020 |
| West 018 | 49.09 / 18.51 / 17.34 | 51.03 / 25.69 / 14.07 | −0.075 |
| East 002 | 22.63 / 17.50 / 19.72 | 30.68 / 13.59 / 24.67 | −0.478 |
| East 006 | 19.74 / 19.39 / 18.27 | 31.71 / 20.49 / 19.54 | −0.014 |
| East 011 | 36.63 / 31.21 / 18.84 | 36.79 / 35.54 / 19.86 | −0.045 |
| East 012 | 35.22 / 33.05 / 20.92 | 35.81 / 20.44 / 33.08 | +0.130 |
| East 018 | 22.20 / 18.49 / 21.88 | 39.71 / 16.58 / 20.91 | +0.017 |

The alternative improved immediate error in three pairs and discounted return in six. Mean return change was +0.0078 and median change was −0.0135. [East 002](../reference/fork/branches/east/alternative-002.json) finished 3.91 mm closer but exceeded the neighbor limit. [High 017](../reference/fork/branches/high/alternative-017.json) gained return by avoiding the breach while finishing farther away. The [V67 trainer](../fork_lab/train.py) can learn from the measured contrast. The original proposal probabilities in the logs describe the archived controller. Neither forced choice was sampled from those probabilities.

## How closely did the restarts agree?

The two restored joint and body state arrays agreed exactly at the fork. The largest discrepancy in tool centers was below 0.001 mm. Independent RGB-D estimates differed by up to 0.086 mm and 0.162°. The exposed state cannot preserve every solver and actuator variable. Repeating the historical command led to up to 6.05 mm of body position difference after one stroke and 12.49 mm by the end versus the historical run. Both comparisons in the table use new attempts. The historical failure identifies the starting point.

## Reproduce

From the repository root with the [analysis environment](../requirements-world.txt) and a C++17 compiler on PATH, verify all original hashes, prefixes, restored state, fresh RGB-D commands and measured returns.

```sh
python -m fork_lab.branch_score reference/fork/branches
python -m unittest discover -s tests -p "test_fork_branch.py"
```

For a fresh [Isaac Sim](PANDA.md) run choose a new output directory. Each family saves its schedule before executing its interventions.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v65-branches'
$model = 'reference/clearance/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u fork_branch.py --out "$root/$split" --split $split --model $model --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
}
python -m fork_lab.branch_score $root --publish
python -m fork_lab.branch_score $root
```
