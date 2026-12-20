# V63 · Can a different contact rescue a failed rollout?

[Schedule](../clearance_lab/branch.py) · [Verification](../clearance_lab/branch_score.py) · [Physical measurements](../reference/clearance/branches/scores.json) · [Return learning](CLEARANCE_LEARNING.md)

**Each intervention arm succeeded once in 16 attempts, on different layouts.** An alternative stroke improved the immediate error on 11 pairs and final error on nine. A useful correction to the first contact can have little effect on the end of the rollout.

## Restart design

We selected four V60 placement failures per family with no previous 20 mm neighbor breach, a completed action and an alternate feasible target command. These are development cases. Indices 22–26 in each V60 family stay in the retention set. The four V64 test shapes and all V64 test resets are held out.

| V60 source | Fork on push 3 | Fork on push 4 | Fork on push 5 |
|---|---|---|---|
| [Low](../reference/clearance/branches/low/schedule.json) | — | 002, 008, 013 | 004 |
| [High](../reference/clearance/branches/high/schedule.json) | — | 009, 019 | 007, 017 |
| [West](../reference/clearance/branches/west/schedule.json) | 000, 006 | 011, 013 | — |
| [East](../reference/clearance/branches/east/schedule.json) | 012, 021 | 001, 011 | — |

For each fork, the factual run repeats the archived command. The alternative uses the lowest base cost among the other feasible target commands with predicted peak displacement at most 20 mm. We alternate execution order within each family. The [shared restart runner](../budget_lab/branch_arm.py) restores object transforms and velocities, joints and estimated joint velocities. It observes the fork again with RGB-D. Both arms of the pair use the archived pre-action candidates for that first command. The frozen V60 planner controls the remainder with fresh feedback, up to five total strokes including the original probe. Only the suffix counts as new physical experience.

The audit checks the original archive digests, state and sensor prefixes, equality of the two restored configurations and all live commands. It reconstructs controller state from past observations, estimated poses and impulses. It includes the original prefix in the neighbor constraint. The original action's logged proposal probabilities describe the old controller. The forced branch is trained as a paired intervention, without treating the overridden action as a stochastic sample from those probabilities.

## Physical results

| Measure | Repeat original | Alternative |
|---|---:|---:|
| Joint passes | 1/16 | 1/16 |
| Neighbor breaches | 1 | 0 |
| Mean final error | 27.72 mm | 25.30 mm |

The 32 continuations added 60 executed strokes, 37,224 physics ticks, 171 visual updates and 32 replans after the forced action. The median reduction in final error was only 0.15 mm. West 006 alone improved from 88.55 to 26.61 mm. It still failed. West 011 improved from 18.43 to 8.99 mm and passed. East 011 moved the other way, from 9.07 to 10.12 mm.

**Restart limitations.** The two new branches agree exactly in their recorded starting joint positions and rigid-body states. Their largest tool-center discrepancy was under 0.001 mm. Perception differed by up to 0.163 mm and 0.724°. Restoring exposed state cannot recover every hidden solver and actuator state. Repeating the historical command produced up to 3.61 mm discrepancy after one stroke and 51.35 mm at the final state versus the original run. Compare the two restarted arms with each other. The historical failure only identifies a starting point.

## Reproduce

Check the published restarts with `python -m clearance_lab.branch_score reference/clearance/branches`. To collect new ones with the [Franka setup](PANDA.md), choose an unused destination.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v63-branches'
$model = 'reference/budget/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u clearance_branch.py --out "$root/$split" --split $split --model $model --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Capture failed in $split" }
}
python -m clearance_lab.branch_score $root --publish
python -m clearance_lab.branch_score $root
```
