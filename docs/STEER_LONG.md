# V43–V44 · Learning when another RGB-D measurement helps

[Learned value model](../reference/steer/long/value.json) · [Held-out camera schedules](../reference/steer/long/evaluation.json) · [V42 baseline](REFINE_LONG.md)

**At the same scheduled camera budget, the learned policy reduced average rotation error from 4.44° to 4.27° across 24 held-out worlds.** For repeatedly struck bodies, error rose slightly from 7.12° to 7.16°. The previous disagreement rule remains the stronger reference for that subset.

## A camera budget shared by eight simulations

Each group contains eight five-body worlds. All worlds get a common RGB-D observation every second. Four can request four additional observations each second, reaching 5 Hz. All decisions are made for the next second using the latest accepted common state and the already prescribed force schedule. This experiment replays cameras recorded in Isaac Sim. The Franka controller has a separate timing and observation loop.

Each RGB-D burst ends at the scheduled time and provides a pose and twist estimate. If a whole-second observation fails for one world, that world keeps its current acquisition rate for the next second. After a successful observation both physical predictors and the recurrent readout restart at that measured state. This makes it possible to evaluate timing policies by switching between cached 1 Hz and 5 Hz trajectories. The [cache builder](../steer_lab/long_inputs.py) checks segment boundaries and source hashes. It scores the estimate at an update time before the image is admitted. Ground-truth poses and contact impulses enter the targets and evaluation only.

## V43 training

The [regressor](../steer_lab/long_value.py) predicts how much a faster camera will help over the next second. For every eligible world-second in the training set, the two rates provide paired labels from the same reset. The label is the inverse hyperbolic sine of the difference in mean orientation error in degrees, slow minus fast. A negative value is allowed. Both rates use the same three frozen V41 hard-replay models, averaging angular errors over models.

The model gets two 1 Hz expert previews with no optional image updates. Features summarize center and orientation disagreement, motion, turns, changes in velocity, swept proximity to other objects and motion near the wall. Only forecast times after the first optional update can contribute. We take the mean and maximum of eight measures, apply log(1 + x), standardize using training statistics and fit ridge regression with penalty 12. We allocate the four fast streams to the largest values subject to the lockout rule.

The 32 development worlds come from F33FIVE, I27FIVE, A29FIVE and S31FIVE. Of 768 world-seconds, **751** began with an initial state or an accepted common observation. We refit with each archive held out in turn before fitting the final weights on all four. The [audit](../steer_lab/long_study.py) checks the previous 1 Hz and 5 Hz scores and V42 selections. Each cohort contributes equally.

| Leave-one-archive-out error | Random | Force magnitude | V42 disagreement | V43 learned value |
|---|---:|---:|---:|---:|
| All bodies, ° | 4.34 | 4.38 | 3.73 | 3.51 |
| Repeatedly struck bodies, ° | 7.17 | 7.20 | 4.70 | 4.96 |

The learned allocation reduced mean error in all four folds. The repeated-contact measure increased in all four. That tradeoff matters for safety-critical contacts. The model was trained for mean angular gain over all objects.

## V44 independent replay

We held out all 24 worlds in the following three 18-second archives. Each has a distinct force schedule, seed and reset population. These are existing recordings with the same held-out object family. The value model was frozen before the held-out scores were computed.

* [I25FIVE](../reference/steer/long/i25five.json) uses seed 25305.
* [R23FIVE](../reference/steer/long/r23five.json) uses seed 23305.
* [S21FIVE](../reference/steer/long/s21five.json) uses seed 21305.

Each eight-world cohort receives 136 common and 288 optional bursts. Random uses the mean of 5,000 allocations with seed 42105 and the same budget and lockouts. The simple command policy ranks the sum of force magnitudes in the upcoming second. V42 ranks expert angular disagreement and predicted turn rates. The learned policy ranks the estimated benefit of refreshing each world.

| Independent test | Random ° | Commands ° | V42 ° | Learned ° | Accepted bursts with learned policy |
|---|---:|---:|---:|---:|---:|
| I25FIVE | 5.30 | 5.24 | 4.59 | 4.49 | 408 / 424 |
| R23FIVE | 4.02 | 4.06 | 4.08 | 3.60 | 417 / 424 |
| S21FIVE | 4.98 | 5.14 | 4.66 | 4.72 | 413 / 424 |
| Overall | 4.77 | 4.81 | 4.44 | 4.27 | 1,238 / 1,272 |

| Repeatedly struck bodies | Random ° | Commands ° | V42 ° | Learned ° |
|---|---:|---:|---:|---:|
| I25FIVE | 11.43 | 11.12 | 8.32 | 8.86 |
| R23FIVE | 7.47 | 5.46 | 8.56 | 8.00 |
| S21FIVE | 6.86 | 6.97 | 4.48 | 4.61 |
| Overall | 8.59 | 7.85 | 7.12 | 7.16 |

The learned model improved overall mean error by 3.9% against V42 and 10.4% against random timing. The largest contribution came from R23FIVE. S21FIVE regressed by 0.06°. Capacity couples the eight worlds in each allocation. Three independent allocation groups give limited evidence for generalization.

For comparison, fixed 1 Hz averaged 7.15° using 136 bursts per cohort. Fixed 5 Hz averaged 2.38° using 712 bursts. These have different observation costs. Across the three full camera streams, registration recovered 31,955 of 32,040 poses. Of 103,680 cached expert steps, 1,470 failed the solver's convergence check. All trajectories and failed updates remained in the scores. The reported means describe prerecorded camera replay with known commands and do not establish wall-clock latency or a closed-loop gain for Franka.

## Reproduce

From the repository root, use the Python environment described for [V42](REFINE_LONG.md#reproduce). These commands verify the checked-in weights, archived predictions and results.

```powershell
python -m unittest discover -s tests -p 'test_steer_long*.py'
python -m steer_lab.long_study reference/steer/long --training
python -m steer_lab.long_study reference/steer/long
```

For a fresh run, keep the V38, V40 and V42 checkpoints and the original camera archives. The middle command reconstructs the three held-out camera streams and reruns both physical experts on CPU. Running it without `--publish` against the reference folder rechecks the saved sensor and solver caches.

```powershell
$dest = 'runs/v44-acquisition'
python -m steer_lab.long_study $dest --training --publish
python -m steer_lab.long_inputs $dest --publish
python -m steer_lab.long_study $dest --publish
```
