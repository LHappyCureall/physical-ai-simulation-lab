# V41–V42 · Hard replay, rotation drift and when to request RGB-D

[Open-loop and camera scores](../reference/refine/long/scores.json) · [Fit history](../reference/refine/long/training.json) · [New simulated worlds](../reference/refine/long/data/manifest.json) · [Acquisition decisions](../reference/refine/long/schedule.json)

**Replaying high-error trajectories gave a small, uncertain change to 84-second orientation error.** Allocating more camera observations to worlds with predicted disagreement had a larger effect. Across four archived camera cohorts the adaptive policy averaged 4.70° on repeatedly struck bodies, compared with 7.17° for randomized timing with the same acquisition budget.

This branch predicts freely moving rigid bodies under prescribed forces. Its rate choices concern multiple recorded worlds sharing a camera budget. The [Franka experiment](REFINE_PROTOCOL.md) uses a separate observation and control loop.

## What the network learns

The [training code](../refine_lab/long_train.py) keeps the two physical predictors and V38 recurrent fusion frozen. A 24-unit GRU reads 44 inputs, including predicted rotations, swept proximity, commanded impulse and the discrepancy between the fused orientation and the experts' midpoint. A bounded three-component increment is mapped to SO(3) and applied to the right of the fused rotation. The maximum correction is 0.6 radians times a gate. The gate scales with half the expert angular separation, saturates at 0.7 radians of half-separation and ramps up with the time since the last accepted state. Position changes can arise from projection of the updated oriented shape and horizontal separation.

* The [training archive](../reference/coupled/training/manifest.json) supplies 192 training and 24 validation worlds with four bodies each over 72 seconds. The readout samples at 10 Hz.
* After the first scene contact, a new onset requires six quiet 60 Hz ticks. A contact requires an inter-object impulse above 0.001 N s. The following one-second windows identify difficult periods during training. Among 23,040 body blocks of 24 samples, 11,264 intersected those periods. The hard pool retained the 2,816 blocks with the largest V38 angular error on affected samples. Dividing the sum by at least five samples limits the influence of short overlaps.
* Each epoch makes 360 updates over all training tracks and 90 more on replayed blocks. Uniform draws from all blocks. Hard draws from the retained quarter of eligible blocks. Both warm up replay with one preceding block when available. The common loss adds half the relative angular increment error to the absolute rotation error.
* Each fit takes 3,600 updates with AdamW, a batch size of 64 and a learning rate of 0.001. Three paired seeds across two methods give **21,600 updates**. Every 150 updates the validation criterion weighs overall angular error by 0.75, post-impact error by 0.25 and increment error by 0.5. The selected steps for Hard were 3,000, 750 and 3,600. The Uniform steps were 3,000, 600 and 1,950.

## Eight new 84-second worlds

Isaac Sim 6.2.0-rc.14 recorded R42BLIND at 120 Hz with CPU PhysX, eight bodies per world and seed 42408. Initial states, material draws and force schedules are fresh. The geometry family is shared with earlier tests. Prediction uses an initial probe and the prescribed forces. The [frozen forecasts](../reference/refine/long/physics.json) include 1,052 and 1,054 unconverged solves out of 40,320 per expert. We retained every trajectory.

| Metric | V38 | V40 clipped | Uniform | Hard, gate removed | Hard |
|---|---:|---:|---:|---:|---:|
| Mean center error, mm | 107.19 | 108.34 | 107.90 | 108.98 | 107.98 |
| Mean rotation error, ° | 103.52 | 101.57 | 103.66 | 104.90 | 103.32 |
| After second scene impact, ° | 61.76 | 61.31 | 61.97 | 70.15 | 61.18 |
| After eighth scene impact, ° | 84.26 | 84.19 | 83.65 | 87.70 | 83.24 |
| Repeatedly struck bodies, ° | 100.67 | 99.65 | 101.52 | 103.71 | 101.45 |
| Last six seconds, ° | 113.43 | 114.50 | 114.24 | 114.11 | 114.01 |
| Rotation increment per 100 ms, ° | 2.90 | 3.64 | 3.06 | 3.15 | 3.10 |

Scene impact rows average all bodies in the first second following that event. The [body-specific check](../refine_lab/long_score.py) uses only the affected object, beginning at its second or subsequent onset following 12 quiet physics ticks. It takes the union of complete one-second windows for that body. In this more specific check Hard had 0.78° more error than V38. Large drift persisted.

Errors for the three fitted seeds were averaged within worlds. From 10,000 paired world resamples, seed 18117, the 95% percentile interval for the mean angular reduction relative to Uniform was −0.17° to 0.80° with an estimate of 0.34°. The reduction relative to V38 was 0.21° [−0.72°, 1.10°]. The gate improved the Hard model by 1.58° [0.54°, 2.72°] relative to disabling it at inference.

## What changes with camera feedback?

Eight earlier F33FIVE worlds supply 24 seconds each of five-body RGB-D bursts. Each estimate is scored through the observation time **before** an accepted measurement resets the two predictors and recurrent state. Failed bursts leave the current prediction running.

| Refresh | Accepted / scheduled | V38 ° | V40 clipped ° | Uniform ° | Hard, gate removed ° | Hard ° |
|---|---:|---:|---:|---:|---:|---:|
| Open loop | 0 / 0 | 74.726 | 74.979 | 75.694 | 82.579 | 75.660 |
| 1 Hz | 182 / 184 | 5.735 | 5.750 | 5.750 | 29.556 | 5.745 |
| 5 Hz | 936 / 952 | 1.481 | 1.486 | 1.482 | 21.734 | 1.481 |

The [allocator](../refine_lab/long_schedule.py) assigns four worlds to 5 Hz and four to 1 Hz every second. It ranks them by angular disagreement plus one eighth of the sum of the two predicted turn magnitudes. Its preview uses only the latest common state and the next second of known control inputs. An unsuccessful whole-second observation locks that world's current rate for one more second. At successful boundaries both candidate forecasts restart from the same state, so alternating between the cached paths preserves the correct history.

The first and last boundaries exclude the initial state and unused end frame. The budget covers 184 common observations and 384 optional observations for each eight-world cohort. A triplet of rendered images counts as one observation. The comparison samples 5,000 random schedules with the same lockout and capacity rules, seed 42105. The rule was explored on F33FIVE and replayed unchanged on three other archives.

| Archive | Accepted / 568 | All, random ° | All, adaptive ° | Repeated bodies, random ° | Repeated bodies, adaptive ° |
|---|---:|---:|---:|---:|---:|
| [F33FIVE](../reference/refine/long/schedule.json) | 552 | 3.61 | 3.28 | 5.55 | 3.54 |
| [I27FIVE](../reference/refine/long/i27five.json) | 524 | 5.19 | 4.41 | 9.10 | 6.66 |
| [A29FIVE](../reference/refine/long/a29five.json) | 563 | 3.95 | 3.37 | 6.62 | 4.56 |
| [S31FIVE](../reference/refine/long/s31five.json) | 538 | 4.60 | 3.88 | 7.43 | 4.02 |
| Mean across cohorts | | 4.34 | 3.73 | 7.17 | 4.70 |

The schedules simulate acquisition choices over prerecorded observations. These estimates assume the next second of commands is available for preview. They measure accuracy under a fixed observation count. They do not measure online scheduling latency or predict hardware success.

## Reproduce

The first commands audit frozen fits, held-out errors, rate comparisons and archived camera schedules with Python 3.12 and PyTorch 2.11.0. For full regeneration of the three additional camera caches, append `--replay` to the last command.

```powershell
python -m unittest discover -s tests -p 'test_refine_long*.py'
python -m refine_lab.long_score reference/refine/long
python -m refine_lab.long_blind reference/refine/long
python -m refine_lab.long_schedule reference/refine/long
python -m refine_lab.long_replicate reference/refine/long
```

To repeat the training, use the V38 cache. The second command additionally reruns all six fits and compares selected parameters.

```powershell
python -m sequence_lab.long_cache runs/r42-cache
python -m refine_lab.long_score reference/refine/long --retrain runs/r42-cache
```

For a new run, retain the V38 and V40 reference archives and use a new output directory. The first command uses Isaac Sim. The subsequent fits, scoring and physical camera forecasts use CPU.

```powershell
$dest = 'runs/r42-repeat'
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --splits r42blind --batch-size 8
python -m refine_lab.long_blind $dest --publish
python -m refine_lab.long_train runs/r42-cache $dest
python -m refine_lab.long_score $dest --publish
python -m refine_lab.long_schedule $dest --publish
python -m refine_lab.long_replicate $dest --publish
```
