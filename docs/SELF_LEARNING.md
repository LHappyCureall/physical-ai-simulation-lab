# V49 · Can Franka learn from the pushes it chooses?

[V46 control baseline](PASSAGE.md) · [V48 comparison](RETURN.md) · [Action selection](../discovery_lab/planner.py) · [Visual residual model](../discovery_lab/model.py)

The V48 controller was faster but placed fewer targets successfully than V46. V49 keeps the stronger V46 controller for evaluation. During exploration, Franka chooses among contact proposals that meet the predicted displacement limit and learns from what its camera sees after each push. The test asks whether those corrections improve the next prediction when V46 supplies **exactly the same action to both models**.

[Matched ordinary-action collection](ACQUISITION.md) · [Next experiments](ROADMAP.md) · [Raw scores](../reference/discovery/scores.json)

**The robot learned from 40 camera observations, but its predictions did not improve consistently.** On 35 target pushes in 12 new layouts, mean position error decreased by 0.13 mm while rotation error increased by 0.10°. The paired intervals for both changes include zero. We keep V46 as the control baseline.

![Mean position and rotation error reductions on all 12 frozen layouts](../reference/discovery/forecast.png)

## What changed in the simulator?

Franka performed 63 pushes on the 16 exploration layouts. The probe was always fixed. Seven subsequent actions targeted a neighbor and 40 targeted the object of interest. The agent saw multiple admissible first commands on 32 decisions and chose a different one from V46 on **15 of them**. The unchanged V46 contact screen limits predicted displacement. Four exploration episodes exceeded the measured 20 mm limit.

| Surface | Alternatives available | Choice changed | Camera labels | Frozen test pushes |
|---|---:|---:|---:|---:|
| [Low](../reference/discovery/low/) | 18 | 9 | 21 | 18 |
| [High](../reference/discovery/high/) | 14 | 6 | 19 | 17 |

One example is [low-friction exploration 000](../reference/discovery/low/explore-000.json). At the fourth push, the agent chose finalist 1 over V46's finalist 2. Its next camera estimate supplied a new label before the fifth push, when it again chose a different command. The episode finished 48.82 mm from the goal. The [label log](../reference/discovery/low/labels.json) includes the full sequence of accepted observations, including those from missed placements.

### Frozen forecast results

| Target error on the same pushes | V46 | After learning | Reduction with paired 95% interval | Layouts improved |
|---|---:|---:|---:|---:|
| XY position | 3.936 mm | 3.807 mm | +0.130 [−0.068, +0.336] mm | 8/12 |
| 3D rotation | 6.258° | 6.357° | −0.099 [−0.423, +0.249]° | 6/12 |

The angular results differed by surface. Mean rotation error increased from 5.92° to 6.27° on low friction and decreased from 6.62° to 6.45° on high friction. Each subgroup has only six layouts. During exploration itself, forecasts made before observing the current push had mean position errors of 2.89 mm for V46 and 3.03 mm for the updating model. Those observations are training data.

V46 controlled all 50 test pushes. These included 12 probes and three neighbor moves, leaving 35 target pushes for the forecast comparison. On 27 of those the target contacted another object. V46 passed 8/12 layouts, with zero measured neighbor breaches. This is the outcome of a single control policy. The forecast comparison alone offers no evidence of improved placement.

The [record and scores](../reference/discovery/scores.json) cover 28 Isaac Sim 6.2.0-rc.14 executions, 113 pushes, 126 decisions and 229 in-push feedback updates. The [low](../reference/discovery/low/freeze.json) and [high](../reference/discovery/high/freeze.json) freeze records pin the model and label hashes. The 40 exploration target estimates used for learning were on average 0.038 mm and 0.035° from the simulator pose. The synthetic tabletop, fixed overhead camera and familiar shapes make this a favorable sensing setting.

## Protocol

The [fixed schedule](../discovery_lab/robot.py) uses two independent surface sessions. Each starts with an empty learner. The object shapes and two friction regimes are familiar from prior work. Target mass, initial poses and goals vary. The planner receives a scan, RGB-D estimates and a summed hand impulse after each stroke. The residual model receives neither the friction class nor the hidden physical parameters.

| Surface | Exploration layouts | Exploration seed | Test layouts | Test seed |
|---|---:|---:|---:|---:|
| Low friction | 8 | 49062 | 6 | 49072 |
| High friction | 8 | 49063 | 6 | 49073 |

The two sessions use separate weights. Each tests new layouts on the surface it explored. The audit compares the scheduled body centers and goal coordinates against each other and the V38–V48 robot schedules at seven decimal places. Each layout allows at most five pushes including the shared probe. Early stops and lost poses remain in the layout counts.

### Choosing an experiment

V46 first reviews candidate queues under five material hypotheses. V49 preserves the probe, any obstacle move selected by V46, the servo law and the predicted whole-path neighbor limit of 20 mm. When V46 chooses a target push, the agent keeps feasible target pushes within 12 mm of the best queue's cost and deduplicates identical first commands. It takes the least costly continuation for each first command. Predicted feasibility can still fail in execution.

For a push with features `x`, the current learner has precision matrix `A`. The selection score is

```text
log(1 + xᵀ A⁻¹ x) + 0.025 × min(σ, 10) − 3 × (extra cost + predicted change in miss)
```

The first term is the increase in log determinant from observing that feature vector. It decreases for directions already sampled. The spread `σ` is the V46 material disagreement in millimeters. Cost and change in first-step miss use meters. The extra cost compares a queue with the V46 winner. The change in miss compares its learned and original forecasts. The highest score wins. An opportunity requires at least two distinct admissible first commands. A changed decision is counted only when V49 chooses another one.

### Learning from RGB-D

The new predictor estimates a target pose correction in the push frame. Its seven inputs are a constant, stroke length, predicted forward travel, predicted lateral travel, predicted yaw change, contact offset and the maximum predicted neighbor translation. Each feature is scaled and clipped to ±2. Each target push after the probe supplies a label from the settled camera estimate minus the earlier V46 forecast. The label consists of forward and lateral errors and a wrapped yaw error. A missing target pose supplies no label.

The learner starts with `A = 16 I` and `B = 0`. After a measured target response `y` it adds `x xᵀ` to `A` and `x yᵀ` to `B`, then solves `A W = B`. Each translation label is clipped at 10 mm and the angular label at 12°. Predictions are limited to 5 mm per axis and 6° of yaw. Yaw corrections rotate the orientation quaternion about the world vertical. The V46 servo still uses its own original forecast and freshly registered in-stroke frames. The learned correction affects exploration choices only.

### Freezing and scoring

The [runner](../discovery_lab/arm.py) writes the label history and model snapshot after the eighth exploration layout, before the first test decision. It makes both learned arrays read-only and disables updates. V46 retains its ordinary within-episode material inference in both conditions. Every test command is the original controller's minimum-cost feasible choice. The learned forecast is recorded before the arm moves and does not steer the arm.

The [audit](../discovery_lab/score.py) reconstructs the camera estimates, scalar hand impulses, candidate choices, servo corrections, learning updates and frozen weights. The simulator's rigid-body states supply evaluation labels only. Primary means weight each executed target push after the probe equally. Position uses planar Euclidean error. Rotation uses SO(3) geodesic error, including any tilt the yaw-only learner cannot correct. A positive reduction favors learning. We draw 5,000 paired bootstrap samples of complete layouts within each friction group using seed 49087.

The primary comparison pairs the frozen V46 predictor and its corrected version. It does not by itself isolate the value of choosing informative actions over learning from ordinary V46 actions. Test placement outcomes describe V46 control. This design cannot show that using learned corrections for control would improve placement.

## Reproduction

Use the project analysis interpreter with the [Python dependencies](../requirements-world.txt) and C++17 g++ available on PATH. The first command runs unit tests without Isaac Sim. The second rebuilds the recorded decisions and checks all measurements against the saved scores.

```powershell
python -m unittest discover -s tests -p 'test_discovery*.py'
python -m discovery_lab.score reference/discovery
python -m discovery_lab.figure reference/discovery
```

To repeat the physical experiment from the repository root, use the local Isaac Sim launcher with Franka assets configured and a fresh destination. Each process collects its exploration data and freezes its own learner before testing. No earlier model needs retraining.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/discovery-new'
$model = 'reference/passage/learning/weights.npz'
foreach ($split in 'low','high') {
    & $sim -B -u discovery_franka.py --out "$root/$split" --model $model --split $split --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Discovery failed for $split" }
}
python -m discovery_lab.score $root --publish
python -m discovery_lab.score $root
python -m discovery_lab.figure $root
```
