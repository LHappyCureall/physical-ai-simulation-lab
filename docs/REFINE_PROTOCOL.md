# V42 · How the paired Franka trials are scored

[Reset schedule](../refine_lab/robot.py) · [Planner](../refine_lab/planner.py) · [Visual servo](../refine_lab/servo.py) · [Scoring](../refine_lab/score.py) · [Statistical tests](../refine_lab/score_metrics.py)

## What counts as success?

Every controller gets up to five simulated pushes, including the common probe. A trial passes only when both conditions hold.

1. The final XY center of the target is within **10 mm** of its requested position.
2. Each neighbor stays within **20 mm** of its own settled XY reset center at every **240 Hz** physics tick. The entire record counts, including the probe, intentional moves, approach, lift and settling.

A brief excursion still counts as a breach if a piece returns by the next camera measurement. We also report the endpoint-only rule to show any disagreements. Angular accuracy is a diagnostic. The task has no terminal yaw constraint. A controller can stop early, exhaust the budget or lose a pose. Every scheduled trial remains in the denominator.

The primary goals are a Full pass rate of **at least 50%** (52 or more of 104) and a measured **planning p95 strictly below 150 ms**. Meeting an observed threshold and establishing an improvement over V38 are separate questions.

## Matched layouts

| Block | Low / high seeds | Layouts per group | Methods, in capture order | Total executions |
|---|---|---:|---|---:|
| Primary | 42062 / 42063 | 52 | V38, Full | 208 |
| Separate ablations | 42072 / 42073 | 6 | Uniform, Blind, Coarse, Full | 48 |

The two runs of Full use distinct layouts. Only the primary block contributes to either target. Each policy in a block receives the same scheduled poses, goal, target mass and friction on each reset. The [generator](../spatial_lab/robot.py) randomizes yaw, goal and obstacle placement, alternates the side of the nearest obstacle and permutes a target mass grid from 0.132 to 0.318 kg. Target friction is 0.187 or 0.477. The geometry family is shared with earlier tests. This measures new layouts within that family.

The scorer checks the 116 new reset-and-goal tuples against one another and all 120 V40 layouts in the V41 replay archive. It verifies that measured starting poses lie within 1 mm and 1° of schedule, checks mass, inertia and friction readback, and requires every planned controller on every reset. Development runs cannot enter the published statistics.

| Method | Change relative to Full |
|---|---|
| V38 | Earlier sequence controller with the same five-stroke limit, after-stroke RGB-D and common probe |
| Uniform | Train the endpoint correction using uniform sampling instead of prioritizing difficult examples |
| Blind | Keep after-stroke RGB-D and disable the within-push visual servo |
| Coarse | Omit the additional local counterfactual candidates at the finish stage |
| Full | V41 prioritized replay, two-stage planning and within-push visual corrections |

The ablation tests measure the effect of changing one component of the closed loop. Later actions can differ once trajectories diverge. The small ablation sample supports exploratory comparisons. No correction for multiple comparisons is applied.

## Which observations reach the controller?

Each decision follows a tabletop RGB-D pose estimate and, after the probe, a scalar hand impulse summed over the last stroke. During post-probe pushes aimed at the target, eligible controllers also sample RGB-D after the first 48 push ticks, then every 16 ticks while the push continues. That gives a nominal **15 Hz in simulation time**. The probe and deliberate neighbor moves get no such updates. A short push can finish before the first sample.

Each update records RGB, depth, the estimated poses, its global tick and the requested XY shift. The requested shift has a 10 mm norm bound and the executor ramps the setpoint. The scorer counts each stroke with a nonzero request once. The actual paddle response can differ from the request. Missing target positions remain missing when counting pose recovery. Position and orientation errors average only recovered target poses.

The scorer registers every saved RGB-D view, checks the update schedule against the measured push phases, verifies action alignment, and measures displacement and contact from the recorded physics trace. The [replay](../refine_lab/replay.py) reconstructs policy decisions and requested servo offsets from observations. Simulator poses and inter-object impulses supply evaluation labels.

## Error and timing conventions

* **Lateral error** is the absolute projection of the final target error onto the perpendicular to the line from the measured initial center to the goal. The signed value is positive to the left. A small lateral error may still leave a large longitudinal error.
* **Near misses** have final XY error above 10 mm and at most 20 mm, regardless of neighbor safety. A trial leaves the goal if a settled post-stroke endpoint was within 10 mm and the final endpoint lies outside.
* **Forecast error** compares the chosen nominal first-stroke prediction against the next measured settled state. This includes the effects of any intervening servo correction. We report full SO(3) geodesic error and absolute wrapped yaw error separately. The transverse forecast error uses the same goal line as the final placement.
* **Consecutive contacts** means that the current stroke and the immediately preceding stroke each had some inter-object impulse above 10⁻⁷ N s. This does not require identical body pairs. Individual contact onsets are counted on unique unordered pairs. These one-stroke errors with refreshed state measure execution mismatch, distinct from the separate long open-loop experiments.
* **Planning p95** pools post-probe searches, including a search that rejects all finalists. The planner clock covers candidate construction, physical prediction, scoring, selection and decision logging. It excludes startup, image processing and robot motion. Separate totals retain all calls, including probes and stops before search.
* **Servo processing** measures image registration and feedback computation separately. It excludes pixel acquisition and rendering. The count over one update period compares that processing time to 16/240 seconds. Neither timing series measures end-to-end wall time.

## Statistical checks

The score files report Wilson 95% intervals for individual pass rates and a two-sided exact McNemar test on discordant matched successes. A gain means the second method passed where the first failed. For each comparison, positive differences favor the second method. Improvements are increases for hits and passes, decreases for errors and breaches.

Paired 95% percentile intervals use 5,000 draws with seed 15137. Each draw resamples entire layouts within the low and high groups separately. A layout carries all of its controllers, strokes and timings. For latency we recompute the pooled p95 in each draw, preserving unequal search counts per layout. When a layout has no search, we leave the latency interval unset because a draw may contain none. These intervals reflect variation across sampled layouts on this host. Fixed controller order and machine load can influence timing.

## Verification

From the repository root, with the original checkpoints, use the following commands to verify the archives and regenerate the figure. The first two block commands perform independent checks before full publication. The complete audit verifies the source hashes and recomputes all metrics.

```powershell
python -m unittest discover -s tests -p 'test_refine_score*.py'
python -m refine_lab.score reference/refine --block paired
python -m refine_lab.score reference/refine --block ablate
python -m refine_lab.score reference/refine
python -m refine_lab.replay reference/refine
python -m refine_lab.figure reference/refine
```

For a new complete experiment with both blocks under a fresh root, invoke `python -m refine_lab.score <root> --publish` once. The scorer refuses to overwrite the scores. The optional `--block paired --split dev --partial` mode inspects development runs without publishing them.
