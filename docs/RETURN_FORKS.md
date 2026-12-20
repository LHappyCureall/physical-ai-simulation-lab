# V47 · Replaying a rejected push in Isaac Sim

The [V47 learner](RETURN_LEARNING.md) uses model forecasts to label commands that the earlier controller considered but never executed. This diagnostic asks a narrower question. When the Franka repeats a failed approach and makes a different third or fourth push, does it immediately finish closer to the goal without disturbing the neighbors too much?

The experiment draws from eight historical **training** layouts. It checks the physical effect of one intervention. It cannot estimate performance on unseen layouts or the probability of finishing after later replanning. The training weights remain fixed. No V48 layout or recording enters this schedule.

## Fixed design

The [selector](../return_lab/fork.py) checks the V47 split, the SHA-256 hashes of the source logs, the original command sequence and the 240 Hz motion record. Only failed V46 full-controller episodes from the paired block are eligible. The first push probes the target and counts toward the push number. No neighbor may have exceeded 20 mm from its own measured reset center before the intervention.

For each friction group, the selector considers push 3 followed by push 4. Within each push it takes one eventual undershoot and one other failure. Undershoot means more than 10 mm remaining along the initial target-to-goal axis at the end of the original V46 episode. The lowest eligible unused case number wins each slot.

Alternatives must appear among the V47 training examples reconstructed from V46's verified feasible queues. Both first commands must push the target and trigger the same camera rate. The Euclidean separation of their four start and end XY coordinates must be at least 3 mm. Among these alternatives we take the lowest frozen V47 cost and break ties by the archived finalist index. The original command stays in the comparison even if V47 preferred it. No physical replay result influences selection.

| Friction | V46 case | Push | Original failure | Finalist index, original → alternative | Servo Hz | First replay |
|---|---:|---:|---|---:|---:|---|
| Low | 046 | 3 | Undershoot | 2 → 0 | 7.5 | Original |
| Low | 005 | 3 | Other | 2 → 1 | 15 | Alternative |
| Low | 003 | 4 | Undershoot | 0 → 1 | 15 | Original |
| Low | 028 | 4 | Other | 0 → 4 | 15 | Alternative |
| High | 016 | 3 | Undershoot | 0 → 1 | 15 | Alternative |
| High | 003 | 3 | Other | 2 → 3 | 15 | Original |
| High | 000 | 4 | Undershoot | 2 → 0 | 15 | Alternative |
| High | 011 | 4 | Other | 1 → 0 | 15 | Original |

Case numbers and finalist indices start at zero. The two friction groups use different layouts even where case numbers coincide.

## Execution and evidence

Each arm of a pair begins with its own physical reset using the scheduled V46 initial poses, masses, inertias, friction and goal. The [runner](../return_lab/fork_arm.py) reuses the [Franka bench](../refine_lab/arm.py). It replays the same prefix commands from reset, including the probe. The controller receives fresh RGB-D frames and recomputes the visual corrections on each run. The archived nominal next pose supplies the servo reference. The alternative uses its own command, forecast and duration. Its update period matches the original, so different push lengths can still produce different numbers of frames.

The replay stops after the intervention and the usual settling interval. It never writes a predicted pose into the simulator. Each group stores its pre-execution schedule, scan and manifest plus JSON logs and compressed arrays for both replays of each case. The arrays include RGB-D at rest and during controlled pushes, servo timestamps and corrections, all rigid body states, robot joints, tool position, measured contact impulses, actions and phase labels.

The [audit](../return_lab/fork_score.py) independently reconstructs the schedule and the camera poses, checks commands and physical property readback, and verifies the servo times and corrections. It reports three prefix comparisons per pair, covering the two replays against one another and each replay against the archived V46 trajectory. It records maximum differences in body position and orientation across the prefix, robot tool paths, joint positions and integrated hand impulse. It also reports how closely the repeated original action reproduced the historical endpoint.

A pair is comparable only if both interventions completed, neither prefix violated the neighbor limit, and all three comparisons at the instant before the intervention are within **3 mm in XYZ and 5° in SO(3)** for every body. Pairwise gain is the original replay's settled planar miss minus the alternative replay's settled planar miss. A clear gain requires at least 3 mm of improvement and no neighbor displacement above 20 mm anywhere in the alternative replay. A clear regression means at least 3 mm more miss. The audit counts newly introduced and avoided breaches separately. It retains incomplete or mismatched pairs in the scheduled count and reports every completed pair's raw differences.

The model's one-step position and rotation errors compare the archived first forecast to the freshly measured settled pose. Predicted gains come from the two nominal forecasts. Physical gains use the two new executions. Passing the joint criterion at this stopping point is a single-step measurement. The original failure classification instead uses the end of the full historical episode.

## Physical results

All [16 replays](../reference/return/forks) finished. **Four of eight pairs passed the comparability checks** against each other and the original recording. Two of those four alternatives improved the next settled target error by at least 3 mm without breaching the neighbor limit. None of the four comparably replayed alternatives produced a clear regression. Mean error reduction among these four was 8.30 mm. This small, selected set cannot establish a population effect.

| V46 layout | Push | Pair gap mm | Pair gap ° | Comparable | Raw gain mm |
|---|---:|---:|---:|---|---:|
| low 046 | 3 | 10.28 | 13.25 | No | 2.73 |
| low 005 | 3 | 0.36 | 0.84 | Yes | 19.51 |
| low 003 | 4 | 77.18 | 1.68 | No | -86.34 |
| low 028 | 4 | 0.48 | 0.64 | Yes | -0.53 |
| high 016 | 3 | 2.32 | 2.16 | No | -2.58 |
| high 003 | 3 | 1.19 | 1.65 | Yes | 0.05 |
| high 000 | 4 | 0.48 | 0.31 | Yes | 14.20 |
| high 011 | 4 | 8.50 | 14.67 | No | 11.62 |

Pair gaps are maxima over the three bodies immediately before the action. The [full audit](../reference/return/forks/scores.json) also checks both resets against the archive. The same earlier commands can lead to different contact outcomes. Low 003 had a 77.18 mm gap before intervention, so its raw loss cannot be attributed to the alternative. All eight cases remain in the report. These pilots ended at the branch and were excluded from V48 training and primary scoring.

## Reproduction

Inspect the selection and run the tests from the repository root with the project Python environment. These two commands read only historical training records and do not start Isaac Sim.

```powershell
python -m return_lab.fork
python -m unittest discover -s tests -p 'test_return_fork*.py'
```

Use the Isaac Sim Python launcher for the two new captures. Each group requires a fresh output directory. The standard six renders, all four layouts and both replay orders are fixed.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/return-forks'
$model = 'reference/return/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim return_forks.py --out "$root/$split" --split $split --model $model
    if ($LASTEXITCODE -ne 0) { throw "Fork capture failed for $split" }
}
python -m return_lab.fork_score $root --publish
python -m return_lab.fork_score $root
```

The first scoring command creates `scores.json`. Repeating it without `--publish` verifies the saved report and the hashes of its underlying captures.
