# V41 · Learning the endpoint error of a Franka push

[Episode index](../reference/refine/learning/episodes.json) · [Training and test scores](../reference/refine/learning/scores.json) · [Paired differences](../reference/refine/learning/historical.json) · [Online correction](../refine_lab/correct.py)

**On 76 held-out strokes, the correction reduced mean target position error from 3.32 to 2.86 mm.** Error perpendicular to the original goal direction rose slightly from 2.22 to 2.25 mm. Replaying difficult strokes more often gave no clear advantage over uniform replay. These results describe forecasts of individual commands. Joint task success also depends on action selection, execution and neighbor motion.

## Keep the policies on each layout together

We reconstructed all 168 [V40 executions](HORIZON.md), including early stops and failed trials. A layout passes when the goal error is at most 10 mm and neither neighbor ever moves more than 20 mm from its settled center at any 240 Hz sample. Episodes with only a probe appear in the index but contribute no post-probe forecast. The index identifies every source archive, physical outcome and partition.

| Partition | Layouts | Episodes | Failed episodes | Executed post-probe strokes | In failed episodes | Following consecutive contact |
|---|---:|---:|---:|---:|---:|---:|
| Training | 92 | 128 | 81 | 420 | 274 | 206 |
| Validation | 16 | 16 | 12 | 54 | 43 | 36 |
| Historical test | 12 | 24 | 10 | 76 | 35 | 39 |

Training uses V40's 12 paired layouts and the first 40 per friction group in its extension. The last eight per group validate. Both controllers from V40's separate 12-layout reserve study supply the test. This historical study had already been reported in V40. We held it out from V41 fitting and checkpoint selection. No V42 captures enter the replay.

The [builder](../refine_lab/learn.py) checks source hashes and reset schedules, then pairs the executed first command of each selected sequence with the corresponding nominal forecast and measured target pose at the end of that stroke. The input uses the archived RGB-D estimate at the start of each stroke. The supervised target comes from the simulator. No unexecuted continuation is labeled as an observed outcome. Consecutive contact means that an inter-object impulse exceeded 10⁻⁷ N s in both this stroke and the preceding stroke. The contacting pair may differ.

## The deployed correction

The base prediction comes from the native contact solver with the previous recurrent endpoint correction. A 25 → 20 → 3 network with tanh activations observes the current RGB-D geometry, first command and predicted endpoints for all three bodies. Features include approach angle, eccentricity, expected target travel and turn, the closest predicted neighbor and predicted neighbor travel. The correction uses neither the eventual failure label nor the next camera image. The goal direction enters the evaluation and planner only.

We train on discrepancies parallel and perpendicular to the push, plus wrapped yaw error. Scales are 5 mm, 5 mm and 7°. The loss uses smooth L1 with a 0.2 transition in normalized units and component weights of 1, 1.5 and 1. The motion gate reaches one when predicted translation divided by 5 mm plus absolute turn divided by 0.15 radians reaches one. A stationary forecast stays stationary.

For each training stroke we add the following terms to a sampling weight of one.

* Add 0.6 if the episode failed.
* Add 0.5 for consecutive contact.
* Add the sum of the absolute normalized transverse and yaw errors, capped at two.

We sample with replacement in proportion to these fixed weights. Failure cases receive 70.79% of the probability mass compared with 65.24% under uniform sampling. Our [uniform comparison](../reference/refine/learning/uniform.json) uses the same architecture, optimizer and random seed. Each model ran 3,000 CPU updates with AdamW, a learning rate of 0.001, weight decay of 0.02 and batches of 64.

Every 100 updates the validation set selects separate translation and yaw gains from 0 through 1 in steps of 0.25. We minimize normalized mean position error plus half the absolute error across the push plus absolute yaw error. The [priority run](../reference/refine/learning/weights.json) selected step 700 and the uniform run selected step 1,100. Both chose gains of 0.75. The deployed bounds are therefore 3.75 mm per push-frame component and 5.25° in yaw.

Each candidate and material hypothesis gets its own first-stroke correction. We left-multiply a world yaw rotation onto the full target quaternion and carry the same position and yaw offsets through later forecast endpoints. Neighbor trajectories and solver contact impulses remain unchanged. This is an approximation for ranking queues. Replanning uses the next observation.

## Held-out results

Lateral error here is absolute projection onto the normal of the line from the initial camera estimate to the goal. This axis is fixed over an episode and may differ from the command's lateral axis. Orientation uses the quaternion geodesic angle in SO(3), including tilt. Each cell gives mean **XY mm / lateral mm / SO(3) degrees** over the same executed strokes.

| Sample | Strokes | Base forecast | Uniform replay | Priority replay |
|---|---:|---:|---:|---:|
| All | 76 | 3.322 / 2.218 / 4.645 | 2.842 / 2.226 / 4.335 | 2.862 / 2.251 / 4.452 |
| In failed episodes | 35 | 3.585 / 2.308 / 5.552 | 3.047 / 2.513 / 5.283 | 3.073 / 2.551 / 5.476 |
| Consecutive contact | 39 | 3.147 / 1.616 / 3.382 | 2.455 / 1.687 / 3.091 | 2.531 / 1.807 / 3.293 |

We resampled whole layouts 5,000 times with seed 41104, retaining all policies and strokes within a sampled layout. The paired mean XY reduction for priority replay was 0.460 mm with a 95% percentile interval of [0.082, 0.851] mm. Equal layout weighting gave 0.397 mm [0.044, 0.785]. The action-weighted lateral and angular reductions were −0.033 mm [−0.256, 0.177] and 0.193° [−0.117, 0.512]. Against uniform replay the XY reduction was −0.020 mm [−0.129, 0.081]. The same 12 layouts underlie all of these intervals.

## Transfer to new layouts

The [transfer audit](../refine_lab/learn_transfer.py) evaluates both frozen networks on the same recorded V38 commands from the new V42 paired study. It checks each layout against the entire V40 schedule, reconstructs the current pose from RGB-D, verifies the executed command and uses its central material forecast. V38 executes these actions without within-stroke visual corrections. This isolates prediction on a fixed set of commands from changes in the action distribution under the V42 planner. Layouts with no post-probe action remain in the case list.

## Reproduce

Use the [world environment](../requirements-world.txt), Python 3.12 and the V40 reference captures. The first audit rebuilds the replay from the source logs. Adding `--retrain` reruns both optimizations and compares the weights and validation histories.

```powershell
python -m unittest discover -s tests -p test_refine_learn.py
python -m refine_lab.learn reference/refine/learning --retrain
python -m refine_lab.learn_transfer reference/refine --historical
python -m refine_lab.learn_transfer reference/refine
```

To regenerate training artifacts in a fresh directory, use the commands below. Run the transfer audit without `--historical` and with `--publish` once the corresponding new robot captures are available in `paired/low` and `paired/high` under the same root.

```powershell
python -m refine_lab.learn runs/refine-new/learning --publish
python -m refine_lab.learn_transfer runs/refine-new --historical --publish
```
