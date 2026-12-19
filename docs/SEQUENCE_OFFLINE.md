# V37 · Can the target fit, and can the arm get it there?

The [V36 failure audit](REACH.md) found 16 ordinary scenes where Full missed and its final review contained no predicted hit. **Across those 16 decisions, another 54,093 admissible strokes yielded one nominal hit. It passed three of the five material tests.** Searching earlier and changing the approach to the neighboring piece merit separate execution tests.

This retrospective uses all 24 ordinary V36 Full trials, including the three successes. There are two different questions. A static fit asks whether the pieces can occupy the desired positions simultaneously. Dynamic search asks whether a sampled action sequence reaches them in the frozen V36 model. Neither measurement counts as an additional robot success.

## How much does freedom to move the neighbor matter?

The [geometric search](../sequence_lab/offline_geometry.py) uses the RGB-D reset poses and scanned tile geometry. It samples 4,096 common target poses within 10 mm of the goal with yaw free, then varies two freedoms of the neighbor closest to the goal. The far neighbor stays at reset. Each pair of tiles belonging to different bodies must have a separating-axis gap of at least 0.5 mm. This planar test assumes upright pieces.

[![Sampled target fits under four different constraints on the near neighbor](../reference/sequence/offline/fit.png)](../reference/sequence/offline/geometry.json)

| Near neighbor | Layouts with a static fit | Among 17 layouts with no post-probe nominal hit |
|---|---:|---:|
| Fixed | 4/24 | 2/17 |
| Free yaw at reset center | 16/24 | 10/17 |
| Translation up to 20 mm at reset yaw | 12/24 | 8/17 |
| Both freedoms | 24/24 | 17/17 |

The [highest-clearance samples](../reference/sequence/offline/geometry.json) with both freedoms had median absolute wrapped turns of 79.23° and median center shifts of 18.67 mm. These are examples of spacious endpoints. The smallest necessary motions could be much smaller. Every added freedom changes the finite sample, so zero hits in a condition cannot exclude a narrow opening. This calculation ignores dynamics, obstacles along the way, paddle access and robot kinematics.

## What changes when the planner can search longer?

The [dynamic study](../sequence_lab/offline.py) reconstructs RGB-D poses and updates the material posterior with only completed pushes and aggregate hand impulses. It reproduces the [V36](REACH.md) finalists and their five-point forecasts using the native contact solver and recurrent pose correction. For each decision we keep the original finalists, generate extra alternatives with deterministic Sobol rays and review up to 40 more sequences on all five material points. Nominal ranking minimizes the larger signed excess over the target and neighbor limits. A hit requires the final predicted center within 10 mm and both neighbor centers within 20 mm of reset at every **forecast** endpoint. Every second contact is checked at each corresponding predicted intermediate pose.

| Decision | V36 screened | Extra screened | Nominal coverage, V36 → expanded | All five points, V36 → expanded |
|---|---:|---:|---:|---:|
| After common probe, two strokes left | 1,293 | 68,322 | 4 → 7 of 24 | 3 → 6 of 24 |
| After V36's next stroke, one left | 2,875 | 82,602 | 7 → 8 of 24 | 6 → 7 of 24 |

Coverage counts layouts with at least one reviewed hit. Counts of screened queues are evaluations, with no global deduplication. The two rows begin at different camera observations. They cannot be combined as a single trajectory or compared as two isolated horizon settings. Labeling uses the [V36 outcomes](../reference/reach/scores/summary.json) only after search. The full sample includes one execution with an earlier breach, which no last stroke can undo.

* The two-stroke search casts 512 staging rays at the target and 128 at each neighbor. It retains up to 18 target prefixes and four per neighbor using overlap at the goal, current drift, path deviation and diversity. Each prefix gets 128 new target rays from its forecast. Of 21,169 neighbor-first sequences, 48 hit under the central material prediction, in two layouts. Both also have target-first hits.
* The final search casts 4,096 target rays per scene. In the 16 previously empty failures, the only new nominal witness appeared in primary low-friction layout 005. Two of the five material points missed.
* All rays use the same scanned approach, clearance, workspace and paddle sweep checks as V35. The intended contact body is temporarily placed first for these checks only. The physical model always keeps the original body order.

The [decision archive](../reference/sequence/offline/search.json) records individual counts, selected commands, per-material errors, contact checks and solver diagnostics. Five of 14,988,060 ticks did not converge, with peak final residual 0.06747. All forecasts were retained. The five material points vary the target's inferred properties and share the same contact model. Agreement across them cannot certify success on the simulated arm. Search ran offline on four CPU workers and is excluded from online planning latencies.

## Reproduce

From the repository root with the V36 archives and a C++17 g++ compiler on PATH, run

```powershell
python -m unittest discover -s tests -p test_sequence_offline.py
python -m sequence_lab.offline reference/sequence/offline
python -m sequence_lab.offline_geometry reference/sequence/offline
python -m sequence_lab.offline_figure reference/sequence/offline
```

For a new study archive, replace the destination of both modules with a new directory under `runs/` and pass `--publish` to each in the order shown. The geometric archive includes the digest of the search results used to group the layouts.
