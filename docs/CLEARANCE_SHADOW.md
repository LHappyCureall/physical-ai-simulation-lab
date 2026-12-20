# V64 · What changed when the rejected update drove the arm?

[Retention and training](CLEARANCE_LEARNING.md) · [Formal evaluation](CLEARANCE_RESULTS.md) · [Capture](../clearance_lab/shadow.py) · [Independent checker](../clearance_lab/shadow_score.py)

**The extra candidate passed 6 of 12 layouts. The retained controller passed 7.** Swapping the networks at the same recorded decisions changed none of the 69 executed post-probe commands across both arms. Repeating the retained model changed the pass label on four layouts. These data leave the benefit of rollback unresolved.

[Verified paired results](../reference/clearance/shadow/results.json) · [Extra recordings](../reference/clearance/shadow/) · [Formal ablation recordings](../reference/clearance/ablate/)

| Network and execution | Passes | Breaches | Final shortfalls over 10 mm | Mean target error | Search calls | Search P95 |
|---|---:|---:|---:|---:|---:|---:|
| Retained · formal `full` | 7/12 | 4 | 1 | 14.38 mm | 35 | 76.24 ms |
| Rejected · extra `full` | 6/12 | 3 | 2 | 15.33 mm | 35 | 85.15 ms |
| Same retained weights · `noadapt` | 7/12 | 2 | 0 | 11.09 mm | 37 | 73.50 ms |

Relative to the formal `full` run, the extra candidate gained two passes and lost three. Both passed four layouts and both failed three. The difference was −8.33 percentage points, with a paired 95% bootstrap interval of −41.67 to +25.00 points resampling layouts within each family. The exact two-sided McNemar p-value was 1.00. The identical-weight `noadapt` arm gained two passes and lost two relative to `full`. No measured search took 100 ms or more. Search excludes image acquisition, feedback and arm motion.

On Low 000, target error was 2.60 mm for the retained controller, 12.59 mm for the rejected update and 16.66 mm on the same-weight repeat. On High 002 the retained arm failed with 22.42 mm error and 20.11 mm drift. The rejected and repeat arms both passed. These illustrate that either result can change across runs despite using the same network.


## Why repeat twelve layouts?

Both V63 updates failed the historical action-likelihood check. The retained round-two weights are identical to the seed. The planned `noadapt` intervention therefore repeats the same model as `full`. Its execution variability is useful context for a **separate diagnostic added after both rollbacks**.

We take the [rejected round-two network](../reference/clearance/learning/round2/candidate.npz), load it into the same controller and execute all twelve reserved ablation layouts in Isaac Sim. These are the same resets as the formal ablations. The extra runs contribute no new independent layouts and are excluded from the primary score, formal ablation score, training and promotion. No candidate is selected using these results.

Each of four target shapes has three layouts. For both policies the goal tolerance is 10 mm, each neighbor's maximum displacement from its own settled reset center is 20 mm over all 240 Hz ticks, and the five-push limit includes the probe. Each fresh execution uses its own RGB-D images, hand impulses and feedback. The V64 `full` comparisons use the retained model within a sequence of five formal arms. The extra candidate runs in a separate process after the original captures. The order and workload differ, so measured latencies are descriptive.

## How to interpret a difference

A change in network output can leave the executed command unchanged. For each executed post-probe decision, the checker freezes the recorded state, previous observations, shortlisted commands and feasibility mask. It reconstructs the original costs and checks that the greedy winner agrees with the execution log. It then swaps only the network and counts changed **first commands**. Queue differences after that first command do not count. We perform this check on both the retained and rejected trajectories. Each has its own camera observations.

This fixed-pool calculation measures local changes in the ranking. It cannot predict the outcome of an unexecuted command. The independent physical executions test closed-loop consequences but also include reset, camera and simulation variation. With three layouts per family, these comparisons cannot establish a general effect of rollback.

The retained arm supplied 35 executed post-probe commands. The rejected update supplied 34. Neither network swap changed the first command on either set of recorded states. The rejected arm also had one search without an executed command. The fixed-pool check excludes stops.

The [score file](../reference/clearance/shadow/results.json) records 168 input hashes covering four formal and four diagnostic capture folders. Replaying the two `full` arms reconstructed 108 decisions and 185 visual feedback updates across 24 executions, 93 strokes and 58,472 physics ticks. These 24 executions include 12 already counted in the formal ablation block.


## Reproduce

Use a full checkout and the [Franka environment](PANDA.md). The scorer verifies original physical traces and candidate traces, checks identities and scheduled resets, replays RGB-D and hand-impulse decisions for both `full` arms, and compares the recording hashes before and after verification. The third arm, `noadapt`, uses the original ablation recordings. The native replay requires a C++17 compiler.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_clearance_shadow.py'
python -m clearance_lab.shadow_score reference/clearance
```

To repeat the diagnostic after a fresh formal ablation capture in a separate root, adjust the launcher and use the published candidate. The runner only accepts six renders, one complete scene family, the `full` mode and the rejected weights verified against their rollback log. Run the publishing command once in the new root.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v64-new'
$model = 'reference/clearance/learning/round2/candidate.npz'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u clearance_shadow.py --split $s --out "$root/shadow/$s" --model $model --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Diagnostic failed in $s" }
}
python -m clearance_lab.shadow_score $root --publish
```
