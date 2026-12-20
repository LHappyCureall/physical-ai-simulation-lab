# V55 · Does exploration carry over to new objects?

[Exploration policy](../continual_lab/explore.py) · [Round handoff](../terminal_lab/explore.py) · [Isaac Sim collector](../terminal_lab/explore_arm.py) · [Decision replay](../terminal_lab/explore_replay.py)

Franka collected **59 new target responses across 24 exploration layouts** in Isaac Sim. The second round used the first round's RGB-D observations to update its forecasts and estimate how informative a proposed push would be. A comparison on the recorded decisions showed a limit of this approach. Earlier experience changed the scores, but the same commands won all ten second-round decisions with alternatives.

The small online learner in this experiment controls exploration. It has separate weights from the model trained later for deployment. The validation results below describe the exploration learner on fixed V46 actions.

## Two rounds and a frozen check

Each surface stream starts empty. Between rounds, the target geometry and friction change, the scene is rescanned, and the corresponding learner resumes. The validation geometry is separate from both exploration rounds. The [schedule](../terminal_lab/robot.py) reserves another set of geometries for the final paired evaluation.

| Block | Surface | Seed | Target / near / far shape IDs | Target friction | Layouts | Target pushes | Cumulative learner updates |
|---|---|---:|---|---:|---:|---:|---:|
| [Round 1](../reference/terminal/round1/low/manifest.json) | Low | 55062 | 11 / 3 / 39 | 0.161 | 6 | 17 | 0 → 17 |
| [Round 1](../reference/terminal/round1/high/manifest.json) | High | 55063 | 32 / 5 / 21 | 0.439 | 6 | 13 | 0 → 13 |
| [Round 2](../reference/terminal/round2/low/manifest.json) | Low | 55072 | 21 / 39 / 11 | 0.227 | 6 | 17 | 17 → 34 |
| [Round 2](../reference/terminal/round2/high/manifest.json) | High | 55073 | 3 / 32 / 5 | 0.515 | 6 | 12 | 13 → 25 |
| [Validation](../reference/terminal/validation/low/manifest.json) | Low | 55082 | 8 / 6 / 14 | 0.205 | 4 | 11 | 34 → 34 |
| [Validation](../reference/terminal/validation/high/manifest.json) | High | 55083 | 25 / 26 / 30 | 0.457 | 4 | 12 | 25 → 25 |

Each round uses 240 Hz PhysX, an overhead RGB-D scan of three separated pieces, a fixed initial probe and a budget of five pushes per layout. Low and high refer to the target's friction. Neighbor friction stays fixed. Each second-round target had appeared as a neighbor in the other stream during round one. The streams do not share weights. These trials measure transfer under changes in object roles, shape and material on one tabletop.

| Block | All pushes | Decisions with alternatives | Commands changed from V46 | Joint successes | Neighbor breaches |
|---|---:|---:|---:|---:|---:|
| Round 1 | 47 | 7 | 3 | 6/12 | 1 |
| Round 2 | 43 | 10 | 7 | 7/12 | 3 |
| V46 validation | 33 | 0 | 0 | 4/8 | 1 |

The action selector was disabled during validation. Joint success requires final XY error ≤10 mm and maximum neighbor displacement ≤20 mm over every physics tick. The rounds use different objects and layouts, so a change in success counts cannot be attributed to learning. All three second-round breaches occurred in the high-friction stream. Predicted displacement limits did not prevent these failures.

## What carries over?

The [V50 decision rule](CONTINUAL_EXPLORE.md) first screens feasible V46 target pushes. It keeps probe and neighbor moves intact and protects a likely terminal hit. For the remaining options, the rule weighs forecast miss, drift, extra cost, disagreement between material hypotheses and information gain. The latter is `log(1 + xᵀ A⁻¹ x)` for a push feature vector `x` and the learner's precision matrix `A`.

A settled target observation supplies two position residuals in the push frame and a wrapped yaw error. A large innovation receives less weight. The learner updates `A` and the weighted response matrix `B` and recovers its coefficients by solving `A W = B`. The next round restores both matrices and the sample count. Reusing the precision matrix lowers the value of repeating familiar motions. A new scan supplies the current shape estimates. No catalog index or true mass enters the visual residual.

The [offline check](../terminal_lab/explore_replay.py) repeats the second-round ranking after starting from an empty learner. It learns from the same recorded responses after each decision. Compared with carrying experience forward, restarting raised mean information gain by 0.05585 across 27 low-friction candidates and 0.06292 across 20 high-friction candidates. Neither stream changed the winning command. These comparisons concern the logged candidate sets alone.

### Frozen one-step forecasts

Both forecasts use the same 23 executed validation target pushes. The original V46 trajectory drives the servo. The saved correction never enters validation control. Simulator poses provide the error reference. The bootstrap resamples entire layouts within each friction group 5,000 times with seed 49087, weighting target pushes equally. Positive reductions favor the learned correction.

| Error | V46 | Frozen exploration learner | Reduction and paired 95% interval |
|---|---:|---:|---:|
| XY | 4.429 mm | 4.594 mm | −0.165 [−0.404, +0.077] mm |
| SO(3) rotation | 5.529° | 5.427° | +0.102 [−0.431, +0.693]° |

The position estimate deteriorated slightly while rotation improved slightly. Both intervals include zero. These eight validation layouts can inform model selection and cannot serve as an independent deployment test.

## Inspect and reproduce

Each folder includes a scan, per-layout JSON plans and NPZ sensor data, `labels.json`, `weights.npz`, a schedule and a manifest. The manifest links the preceding round by hash and records counts before and after the session. In a target plan, `predicted[0]` is the uncorrected V46 forecast for the selected command and `visual_model.pose` is the pre-execution alternative forecast. The `test-*` files in the validation block contain no exploration updates.

The [replay](../terminal_lab/explore_replay.py) verifies the two chronological chains, recomputes shape scans from RGB-D, reconstructs all 141 planner decisions and 242 visual servo updates, checks the learner snapshots and prints the summary above. The simulator is unnecessary for this check. Use the [analysis dependencies](../requirements-world.txt) with a C++17 compiler available as g++.

```powershell
python -m unittest discover -s tests -p 'test_terminal_explore*.py'
python -m terminal_lab.explore_replay reference/terminal
```

To repeat the collection, use the local Isaac Sim launcher and a new output root. Keep the round order within each surface stream. The published run used separate processes for the two streams.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/terminal-new'
$model = 'reference/passage/learning/weights.npz'
foreach ($split in 'low','high') {
    foreach ($block in 'round1','round2','validation') {
        & $sim -B -u terminal_explore.py $block --out "$root/$block/$split" --split $split --model $model --renders 6
        if ($LASTEXITCODE -ne 0) { throw "Collection failed for $block/$split" }
    }
}
python -m terminal_lab.explore_replay $root
```
