# V71 · When a different fourth push leaves room for a fifth

[Selection and interventions](../cycle_lab/branch.py) · [Physical replay](../budget_lab/branch_arm.py) · [Verification](../cycle_lab/branch_score.py) · [Scores](../reference/cycle/branches/scores.json) · [Measured returns](../reference/cycle/branches/returns.json)

**The alternative passed on three layouts, the repeat on two.** Only High 016 switched from failure to success. Both attempts passed Low 017 and High 002. The alternative caused one new neighbor breach on West 018. Mean final target error rose from 19.38 to 19.59 mm. These 16 pairs are development data selected for historical failures.

## One useful change and one costly change

In [High 016](../reference/cycle/branches/high/schedule.json) the alternative changed heading by 30.52°, shifted the start laterally by 30.02 mm and shortened the stroke by 5.04 mm. The [repeat](../reference/cycle/branches/high/factual-016.json) ended push four 15.67 mm from the goal and found no verified fifth action. The [alternative](../reference/cycle/branches/high/alternative-016.json) ended that push 14.95 mm away. It found a fifth action, reaching 9.14 mm of error with 18.21 mm of peak drift. The original fourth command had a higher predicted reach probability and a higher predicted return. The physical continuations reversed that ranking.

[West 018](../reference/cycle/branches/west/alternative-018.json) shows the opposite risk. Its alternative was 8.09 mm closer after push four and 0.99 mm closer at the end. Peak neighbor drift reached 20.83 mm. The resulting discounted return fell by 0.505.

## Selection before execution

We took the [V68 full controller](FORK_RESULTS.md) on layouts 000–021 in each family. Layouts 022–026 stay in the retention set. An eligible archive must have executed push four, ended outside the 10 mm goal, stayed inside the 20 mm neighbor limit for the entire episode and retained another feasible finalist with a distinct fourth command. The audit reconstructs this filter over all 88 development layouts. All 16 eligible layouts were included.

The [V65 experiment](FORK_BRANCH.md) ranked alternatives by predicted reach probability. Here the score combines predicted return, reach probability, a geometric contrast bonus and a penalty for predicted drift over 16 mm. Feasibility and the 20 mm predicted drift ceiling still apply. The scores use the archived candidate pool before any new outcomes are available.

```text
contrast = 0.40 min(angle / 25°, 1)
         + 0.35 min(offset / 18 mm, 1)
         + 0.25 min(abs(length change) / 15 mm, 1)
score    = predicted return + 0.25 reach + 0.20 contrast
         − 0.015 max(predicted peak drift in mm − 16, 0)
```

Angle is the unsigned heading difference. Offset is the absolute change in start projected perpendicular to the original direction. The signed length change compares the two start-to-end distances. Ties favor lower planner cost, then lower candidate index. The geometric weights are fixed heuristics. The new rule changed the alternative index relative to V65 in West 004, West 006, West 007 and East 020. All four remained failures. **High 016 would have selected the same alternative under the earlier rule.** The one additional pass cannot establish an improvement from the new ranking.

## Physical measurements

Within each family the order of the two attempts alternates. The repeat executes the archived fourth command. The alternative issues the chosen different fourth command. Both use fresh RGB-D feedback and a new fifth decision by the frozen V68 controller. The repeat in High 016 and the alternative in East 008 stopped at push four because no trajectory passed verification. Both count in the results.

The first triple gives angle in degrees / lateral offset in mm / change in length in mm. The next two give target error after push four / final target error / largest neighbor displacement in mm. Each return change subtracts the repeat from the alternative. The [reward function](../budget_lab/train.py) uses progress, stroke cost, final goal error and any neighbor limit breach. The fourth decision receives the measured return through termination at discount 0.94.

| Layout | Change in stroke | Repeat | Alternative | Return change |
|---|---:|---:|---:|---:|
| Low 005 | 0.0 / 18.0 / −3.1 | 44.37 / 48.69 / 13.78 | 44.37 / 40.92 / 15.97 | +0.080 |
| Low 013 | 63.2 / 91.7 / −8.3 | 22.52 / 22.16 / 16.04 | 26.51 / 11.88 / 17.20 | +0.106 |
| Low 017 | 0.0 / 0.0 / −3.2 | 9.85 / 4.20 / 7.39 | 11.07 / 5.76 / 5.44 | −0.005 |
| High 002 | 1.4 / 4.4 / −4.4 | 24.66 / 8.63 / 17.47 | 28.41 / 8.41 / 16.89 | −0.000045 |
| High 013 | 91.4 / 199.5 / +9.2 | 33.38 / 12.48 / 14.05 | 29.21 / 18.50 / 17.52 | −0.062 |
| High 016 | 30.5 / 30.0 / −5.0 | 15.67 / 15.67 / 18.42 | 14.95 / 9.14 / 18.21 | +1.271 |
| West 004 | 30.5 / 15.4 / +3.8 | 22.35 / 16.14 / 15.65 | 22.85 / 22.52 / 12.24 | −0.066 |
| West 006 | 35.6 / 30.0 / +10.3 | 22.50 / 20.51 / 17.32 | 22.95 / 21.81 / 15.21 | −0.014 |
| West 007 | 19.3 / 17.3 / +23.3 | 35.75 / 31.37 / 15.83 | 39.12 / 26.04 / 17.39 | +0.054 |
| West 016 | 13.8 / 50.6 / −2.4 | 10.53 / 11.34 / 17.64 | 17.00 / 16.03 / 16.87 | −0.050 |
| West 018 | 6.5 / 7.0 / +4.1 | 50.31 / 25.80 / 16.35 | 42.22 / 24.81 / 20.83 | −0.505 |
| West 019 | 30.5 / 23.4 / +19.3 | 41.24 / 17.72 / 19.64 | 38.17 / 17.66 / 19.68 | +0.001 |
| East 005 | 56.7 / 132.6 / +0.5 | 14.19 / 10.21 / 15.22 | 13.83 / 13.88 / 16.61 | −0.038 |
| East 008 | 18.6 / 7.8 / +1.0 | 29.42 / 22.39 / 19.70 | 31.98 / 31.98 / 19.70 | −0.095 |
| East 015 | 2.8 / 4.1 / −6.5 | 32.89 / 13.39 / 17.14 | 36.72 / 14.16 / 17.26 | −0.009 |
| East 020 | 11.0 / 47.1 / −3.5 | 35.33 / 29.48 / 17.83 | 34.10 / 29.93 / 16.92 | −0.004 |

Six alternatives reduced fourth-push error, seven reduced terminal error and five improved return. The mean return change was +0.0416, the median −0.0066. Median XY error between the fourth-push target forecast and measured center was 1.79 mm for repeats and 1.38 mm for alternatives. The [training code](../cycle_lab/train.py) uses the measured pair outcomes. The logged candidate probabilities describe the original controller before intervention.

## Restart limits

The audit checks the archived source hashes, the original three-push prefix, restored poses and velocities, and the commands reconstructed from measured RGB-D and hand impulse history. Both new arms started with identical recorded body and joint states. The maximum tool center difference was below 0.001 mm. Visual pose estimates differed by up to 0.169 mm and 0.148°. Hidden solver and actuator state can vary after restoration. Repeating the historical fourth command gave up to 6.08 mm of body-position difference after that push and 16.15 mm by termination compared with the original episode. High 002, a [previously recorded failure](FORK_VIDEO.md), passed on both restarts.

Only the suffixes after restoration count as new data. Together they produced **62 executed pushes, 38,465 physics ticks, 172 visual feedback updates and 32 fifth-push decisions**. Neighbor limits include the original prefix.

## Reproduction

In the [analysis environment](../requirements-world.txt) with a C++17 compiler on PATH, verify the recorded interventions and run the tests from the repository root.

```sh
python -m cycle_lab.branch_score reference/cycle/branches
python -m unittest discover -s tests -p "test_cycle_branch.py"
```

For fresh [Isaac Sim](PANDA.md) captures, choose an unused output location. Each family writes its schedule before executing its interventions.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v71-branches'
$model = 'reference/fork/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u cycle_branch.py --out "$root/$split" --split $split --model $model --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
}
python -m cycle_lab.branch_score $root --publish
python -m cycle_lab.branch_score $root
```
