# V100 · The second push in six recordings

[Trial results](TANDEM_RESULTS.md) · [Comparison selector](../tandem_render.py) · [Studio recordings](../tools/tandem_video.py) · [Replay encoder](../tools/tandem_replay_video.py)

Each controller gets up to five pushes, including a probe. A placement passes when the yellow target finishes within **10 mm** of the goal center and neither neighbor has moved more than **20 mm** from its starting center at any physics tick. A neighbor can return to its starting point and still fail the test.

The comparison films resolve the target's remaining error along and across the line joining the start to the goal. Both numbers on screen are magnitudes. Their Euclidean norm is the total error. The evidence JSON retains both signs, with positive longitudinal error for a shortfall and positive lateral error to the left.

When the V100 ranking changes the next command, a small overlay compares the original feasible winner on that same V100 candidate set with the command actually sent to Franka. The dashed arrow is an alternative from the same observation. V46 in the left panel has its own camera observations, physical execution and candidate set. A comparison between those two executions alone cannot identify which scoring term caused a result.

## Two selected outcomes

| Layout | V46 error / peak drift | V100 error / peak drift | Files |
|---|---:|---:|---|
| Low 017 | 101.00 / 15.62 mm | **1.34 / 6.37 mm** | [Film](../reference/tandem/action-pair.mp4) · [Poster](../reference/tandem/action-pair.png) · [Evidence](../reference/tandem/action-pair.json) |
| West 001 | **4.60 / 18.59 mm** | 3.28 / 22.12 mm | [Film](../reference/tandem/regression-pair.mp4) · [Poster](../reference/tandem/regression-pair.png) · [Evidence](../reference/tandem/regression-pair.json) |

The selector inspected all 108 [paired layouts](../reference/tandem/scores/paired.json). Eight passed only under V100 and ten only under V46. Within each group it preferred a change of intended body on push two in the same candidate pool, then a changed second command, then a second-push body difference across executions, then a later reranking. Ties use ascending case number followed by Low, High, West, East. These are illustrative cases selected after testing.

### Low 017 · A direct route after the probe

Both arms started from the same layout. After the probe their measured target positions differed by 0.61 mm. [V46](../reference/tandem/paired/low/v46-017.json) then pushed the red neighbor 15.62 mm, leaving the yellow target 101.00 mm from its goal. Franka could find no subsequent verified trajectory within the drift limit.

[V100](../reference/tandem/paired/low/full-017.json) instead pushed the target to within 38.24 mm, then 35.77 mm and finally 1.34 mm. Peak neighbor displacement reached 6.37 mm. At push two the learned model had assigned a 51.8% chance of eventual success. The cost gaps allowed the arm to skip its V98 call on that push.

The winning first command remained unchanged when the additional costs were removed from each V100 candidate pool. The two executions chose different bodies under different observations. This example illustrates the difference in routes while leaving the cause of that difference unresolved.

### West 001 · A smaller miss with too much drift

At push two [V100](../reference/tandem/paired/west/full-001.json) assigned an 88.4% chance of success and forecast 14.00 mm of eventual peak drift. On the third push it moved the red neighbor. On the fourth, ranking changed the selected candidate from index 2 to 4, moving the entire stroke sideways by 14.15 mm.

| Candidate on push four | Cost before joint terms | Goal geometry | Drift reserve | Final cost |
|---|---:|---:|---:|---:|
| 2 · original winner | −26.650 mm | +1.118 mm | +0.546 mm | −24.985 mm |
| 4 · executed | −26.354 mm | +1.142 mm | +0.199 mm | −25.012 mm |

Lower cost wins. The smaller drift penalty made candidate 4 cheaper by only 0.027 mm. The actual stroke left 34.93 mm of target error, including 34.16 mm across the line. A fifth push brought the target within 3.28 mm, but the red neighbor passed the 20 mm threshold at tick 2,839 (11.83 s) and reached 22.12 mm. [V46](../reference/tandem/paired/west/v46-001.json) had already passed in four pushes with 4.60 mm of target error and 18.59 mm of peak drift. The unchosen command in the overlay has no measured outcome in this execution.

## East 010 · Why the planner chose the red neighbor

![Second-push comparison of the original target stroke and the selected neighbor stroke](../reference/tandem/second-push.png)

[Full-resolution poster](../reference/tandem/second-push.png) · [Candidates and checksums](../reference/tandem/second-push.json) · [Measured execution](../reference/tandem/paired/east/full-010.json) · [Poster code](../tools/tandem_decision.py)

This separate example shows a genuine change of intended body within the same V100 decision. The top view uses measured poses at tick 641 and the original tile geometry. Labels #1 and #3 follow the interactive website and correspond to raw indices 0 and 2. Four of five candidates were feasible.

Both the base solver and the intermediate ranking preferred #1. The learned placement and return terms also favored #1 over #3. The drift reserve added 1.401 mm to #1 and zero to #3. After adding every term, #3 won by **0.02264 mm of cost**. Removing the drift reserve alone restores #1 on that same candidate pool.

Franka contacted the red neighbor and moved its center 11.21 mm during push two. Peak drift across the whole V100 run reached 17.78 mm. The target still finished 25.19 mm from the goal. V46 also missed and exceeded the neighbor limit. The figure records an action change and a failure. It provides no execution of #1 from the identical post-probe state.

## Four live studio recordings

The first V100 run from each family was captured directly in Isaac Sim at 15 fps. Each 1600 × 900 film shows the latest RGB-D observation, measured motion and a synchronized V46 goal-distance trace from the same starting layout. The second-push inset reports the model's **forecast of the final** longitudinal and lateral error magnitudes, followed by predicted peak neighbor drift. The right panel reports current measurements. On later strokes the inset gives a one-step sideways forecast. An angular probability, when available, is the chance that the orientation error after that push will exceed 30°. An explicit skip means the angular term could not change the selected command.

| Layout | V46 error / peak drift | V100 error / peak drift | Studio frames | Files |
|---|---:|---:|---:|---|
| Low 000 | **7.29 / 9.92 mm** | **8.93 / 10.52 mm** | 119 | [Film](../reference/tandem/low-pair.mp4) · [Poster](../reference/tandem/low-pair.png) |
| High 000 | **8.56 / 16.23 mm** | **6.58 / 15.26 mm** | 158 | [Film](../reference/tandem/high-pair.mp4) · [Poster](../reference/tandem/high-pair.png) |
| West 000 | 14.60 / 14.94 mm | 12.60 / 16.22 mm | 196 | [Film](../reference/tandem/west-pair.mp4) · [Poster](../reference/tandem/west-pair.png) |
| East 000 | 10.26 / 17.40 mm | **9.53 / 17.40 mm** | 158 | [Film](../reference/tandem/east-pair.mp4) · [Poster](../reference/tandem/east-pair.png) |

- [Low 000](../reference/tandem/paired/low/full-000.json) shows a side contact on push three reducing total error from 20.61 to 8.93 mm. Both controllers passed.
- [High 000](../reference/tandem/paired/high/full-000.json) shows V100 changing the second command on its own shortlist. It finished in four strokes, one fewer than V46.
- [West 000](../reference/tandem/paired/west/full-000.json) finished only 2.08 mm short along the line but 12.42 mm to the side. Both controllers kept the neighbors within bounds and both missed the goal.
- [East 000](../reference/tandem/paired/east/full-000.json) passed with 0.47 mm to spare. The second-push model had predicted just a 32.4% chance of success. V100 left its initial command ranking unchanged on every push of this execution.

## Replay checks

The two comparison films use Isaac Sim 6.2.0-rc.14 to restore recorded joint positions and all three object poses. Playback advanced zero physics ticks. The replay checks joint positions, restored transforms and the tool center point at every sample. The table gives the largest tool center point discrepancy across both views.

| Film | V46 views | V100 views | Maximum error | Held ticks | Encoded frames |
|---|---:|---:|---:|---|---:|
| Low 017 | 159 | 317 | 0.06063 mm | 896 and 2,152 | 497 |
| West 001 | 315 | 393 | 0.06081 mm | 896 and 2,144 | 573 |

Each comparison uses 1920 × 1080 frames at 30 fps. The renderer samples every eighth tick on the shared 240 Hz clock and includes each arm's final state. The view freezes once that arm stops. Both films add 1.5 seconds at each indicated decision and three seconds at the end. File hashes in the evidence JSON cover the recordings, model checkpoints, restored camera sequences, exported film and poster. All six MP4 streams passed full decoding. [Unit tests](../tests/test_tandem_video.py) check skipped estimates, selection order and evidence for the chosen commands.


## Reproduce the films

Run the following commands from the repository root. Selection needs only the paired archive and Python dependencies. Rendering uses the Isaac Sim launcher. Encoding requires FFmpeg with libx264. Use fresh output directories for each run.

```powershell
$root = 'reference/tandem'
$work = 'runs/v100-comparisons'
$sim = 'C:/omninverse/python.bat'
python -m tools.tandem_decision $root --out "$work/video"
if ($LASTEXITCODE -ne 0) { throw "Decision poster failed" }
foreach ($direction in 'gain','loss') {
    python tandem_render.py $root --direction $direction --select
    if ($LASTEXITCODE -ne 0) { throw "Selection failed for $direction" }
    & $sim -B -u tandem_render.py $root --direction $direction --out "$work/$direction"
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for $direction" }
    python -m tools.tandem_replay_video $root "$work/$direction" --out "$work/video"
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $direction" }
}
```

The original studio JPEGs are temporary. The four compressed films and measured trajectories are archived. To record a new first trial in each family, run these commands. Fresh executions can produce different measurements.

```powershell
$sim = 'C:/omninverse/python.bat'
$studio = 'runs/v100-studio'
$model = 'reference/tandem/learning/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u tandem_franka.py paired --out "$studio/paired/$split" --model $model --split $split --renders 6 --studio --count 1
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
    python -m tools.tandem_video $studio $split
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $split" }
}
```
