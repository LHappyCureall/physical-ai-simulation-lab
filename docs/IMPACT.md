# V13 · When collisions cascade

[Offline player](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/impact/replay.html) · [中文说明](README.zh-CN.md) · [Frozen protocol](IMPACT_PROTOCOL.md) · [Checkpoints](../reference/impact/models/) · [PhysX data](../reference/impact/data/) · [Training inputs](../reference/impact/training/)

A push and its reversal can deliver the same total impulse as a gentler sustained force. If a sphere hits another sphere between those pushes, the two plans can send it in different directions. We asked how long a model can track the resulting motion from the initial state and the force commands alone.

**Timing mattered.** In 128 trajectories with reversals every 25 ms, averaging the commands in each 100 ms block gave 292.83 mm mean error over ten seconds. Preserving the original 120 Hz commands reduced that to 94.77 mm with the same model. The paired gain was 198.06 mm, with a 95% bootstrap interval of 183.03 to 212.72 mm. The full-rate input won in 127 of 128 trials.

[![Forecast error over time and one-second windows following a collision chain](../reference/impact/results.png)](../reference/impact/rapid/scores.json)

## What was trained

Isaac Sim 6.2.0-rc.14 ran CPU PhysX at 120 Hz in 0.90 m square arenas. A headless run recorded 1,920 training trajectories and 96 validation trajectories of ten seconds each. The two learning stages ran on an RTX 4090 using PyTorch 2.11.0 with CUDA 12.8. We [published the models, sampling code and scoring protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/73232e364f6c54f80bba5605754e760738041732) before collecting the held-out trajectories.

| Stage | Training examples | Parameters | Updates | Validation selection |
| --- | --- | ---: | ---: | --- |
| [Contact network](../impact_lab/train.py) | 80,492 rebounds and 67,097 separating contacts | 2,941 | 120,000 | [110,000](../reference/impact/models/contact.json) at 119.20 mm, 120 Hz |
| [Trajectory mixer](../impact_lab/mix_train.py) | 1,920 sets of nine trajectories, 100 time points per body | 1,540 | 20,000 | [7,000](../reference/impact/models/mix.json) at 105.12 mm, 10 Hz |

**Contact model.** At each tick a fixed integrator applies force and drag, builds nearby sphere and wall pairs, and applies the learned response in the contact normal. Opposing impulses preserve the pair's linear momentum. The two learned outputs distinguish the velocity after the impact from how far the bodies move during the tick. Training uses isolated contacts and the network receives material IDs. During rollout, simultaneous edges contribute in one additive pass. A small error in one response can change which pairs touch next.

**Longer forecasts.** The central prediction is accompanied by eight forecasts with small initial perturbations, scaled by 3 µm per position component and 12 µm/s per velocity component. The second network learns a weighted position from the central prediction, their mean, their smoothed geometric median and the arena centre. It sees only predicted positions, speeds, dispersion and elapsed time. Training minimizes mean Euclidean distance across each sampled sequence plus 0.25 times the endpoint distance. The contact model stays fixed. The mixer estimates a point per time and body and cannot preserve every contact constraint.

**Scope.** These are simulated frictionless spheres in a plane, with known initial position, velocity, mass, radius, material category and prescribed centre-of-mass forces. This experiment isolates motion prediction. It does not evaluate image perception, unknown object geometry, a Franka controller or hardware. The tests differ from the [V6 visual forecast](VISUAL.md) and [V12 single-panel tasks](JOINT.md).

## Held-out motion

Test and rapid share 128 initial conditions, actuator choices and impulse budgets. Crowded adds 96 six-sphere scenes. Training used four spheres and 50, 100 or 200 ms force intervals. Distances below average over bodies and all 1,200 future ticks in each world, then over worlds. Only the last row uses extra observations.

| Mean position error in mm | [Four spheres, 200 ms](../reference/impact/test/scores.json) | [Four spheres, 25 ms](../reference/impact/rapid/scores.json) | [Six spheres, 200 ms](../reference/impact/crowded/scores.json) |
| --- | ---: | ---: | ---: |
| Newton restitution | 288.82 | 240.29 | 311.67 |
| Calibrated formula with known restitution | 227.14 | 180.90 | 252.80 |
| Learned contact model with 100 ms command averages | 145.38 | 292.83 | 193.50 |
| Learned contact model with full commands | 145.38 | 94.77 | 193.50 |
| Geometric median of nine forecasts | 126.56 | 87.90 | 167.94 |
| Learned mixture | 122.12 | 86.05 | 161.83 |
| **Mixture with overlap correction** | **122.29** | **86.10** | **162.53** |
| Single model with nine noisy state updates | 5.08 | 3.93 | 5.77 |

The 200 ms commands are constant within each 100 ms window. Their averaged and full-rate versions therefore coincide. Rapid trajectories had fewer detected pair onsets than their matched counterparts (1,472 versus 1,860) and a lower measured mean speed (0.373 versus 0.500 m/s). A shorter force interval does not imply a harder trajectory. Compare the two command representations **within** a split.

The corrected mixture improved on the single model by 23.09 mm on test, 8.67 mm on rapid and 30.97 mm on crowded. The paired 95% intervals were [18.88, 27.35], [4.35, 12.85] and [25.85, 35.96] mm, respectively. The learned mixture alone had a smaller advantage over the simpler geometric median on rapid, 1.85 mm with a 95% interval of −0.27 to 4.03 mm. This experiment does not establish a consistent advantage from learning the mixer on that split.

### Where the error accumulates

| Corrected mixture | At 1 s | At 5 s | At 10 s | After a chain | After a chain with a reversal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test | 1.91 | 94.25 | 304.84 | 76.17 | 98.21 |
| Rapid | 2.88 | 59.48 | 231.59 | 34.01 | 32.77 |
| Crowded | 4.02 | 171.11 | 320.76 | 135.02 | 143.48 |

All values are in mm. A chain links two different contact pairs sharing a body within 400 ms. The final column also requires a reversal on a participant within 250 ms of the second contact. Event scores cover the next full second **without resetting the model**. Windows can overlap. They include any drift already accumulated. The last column covers 235 windows in 93 worlds, 389 in 128 and 452 in 96 respectively. The protocol gives each eligible world equal weight.

**Geometry.** In the uncorrected mixture, at least one pair overlapped by more than 5 mm in 22.70%, 11.20% and 40.20% of future ticks. Per-frame wall clamping and pair separation brought those rates to zero in all three sets. This postprocessing does not enforce velocity continuity or momentum conservation across frames. PhysX itself can show transient overlap at this time step.

**Feedback.** We separately refreshed the single model using simulated state measurements with Gaussian noise of 0.2 mm and 5 mm/s per component. The prediction at each whole second is scored before the refresh. At ten seconds the errors were still 17.16, 9.94 and 19.13 mm respectively. The low time averages in the feedback row depend on these nine additional observations.

## Inspect a failure

Open the saved player at **rapid-127**. At 75 ms, sphere 3 is close to both 2 and 4. Mean position error is just 1.12 mm at that instant, yet one velocity error already exceeds 50 mm/s. At one second the position error has grown to 236.14 mm. The single model averages 374.61 mm on this trial and the corrected mixture still averages 361.67 mm.

The viewer includes four examples per split at the lowest, middle, 90th-percentile and highest single-model errors. It displays the measured and predicted XY positions at 30 Hz. One interval can include multiple changes of force. The full measurements and evaluation use 120 Hz.

**Post-hoc diagnostic.** We restarted the learned model from each measured pair onset and examined the maximum one-step velocity error across bodies. This [additional check](../reference/impact/diagnostics.json) uses a threshold chosen after viewing failures. It leaves the frozen scores untouched.

| Geometry before the tick, excluding nearby walls | Onset ticks | Above 50 mm/s |
| --- | ---: | ---: |
| One isolated pair | 5,568 | 3 |
| A sphere within the contact margin of at least two others | 57 | 21 |

The remaining 477 onset ticks did not match either condition. A shared neighbour indicates proximity, without necessarily implying simultaneous impulses. The small, correlated sample is descriptive. It points to a weakness of summing independently predicted impulses when contacts share a body. A future controlled comparison could train on connected groups of contacts and solve their impulses jointly.

## Reproduce

Python 3.12 and the [analysis dependencies](../requirements.txt) suffice to replay the frozen models using NumPy. The audit checks digests, matched force budgets, checkpoint selection, all three scorecards, the post-hoc diagnostic and all viewer examples. The optional player check uses Playwright and Chromium.

```powershell
python -m unittest discover -s tests -p "test_impact*.py"
python -m impact_lab.audit reference/impact
python -m impact_lab.score reference/impact/data reference/impact/models runs/v13-scores
python -m impact_lab.diagnose reference/impact runs/v13-diagnostics.json
python -m impact_lab.viewer runs/v13-scores/viewer.npz runs/v13.html
python -m tools.impact_figure runs/v13-scores runs/v13.png
$env:CHROME_CHANNEL = "msedge"
node tests/impact_replay.cjs
```

Install [training dependencies](../requirements-world.txt) for optimization. Both trainers accept `--device cpu`. The two public training archives support rerunning each stage independently. The archived mixer inputs correspond to the released contact model. If the contact checkpoint changes, regenerate the mixer inputs for a fully coupled experiment.

```powershell
python -m impact_lab.train reference/impact/training runs/edge-fit
python -m impact_lab.select_model runs/edge-fit reference/impact/training/val.npz runs/edge-model
python -m impact_lab.mix_train reference/impact/training/mixer runs/mixer-model
```

To regenerate the raw training trajectories and couple the two stages, use Isaac Sim's Python for capture and the analysis environment for the remaining steps. Use new output directories. The full raw training archive stays local. Its hash, extracted edge records, validation data and mixer inputs are public.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u impact_generate.py --out runs/impact-dev --splits val train --batch-size 48
if (!(Test-Path runs/impact-dev/complete.txt)) { throw "Missing development trajectories" }
python -m impact_lab.contacts runs/impact-dev runs/edges
python -m impact_lab.train runs/edges runs/fit
python -m impact_lab.select_model runs/fit runs/impact-dev/val.npz runs/models
python -m impact_lab.ensemble runs/impact-dev runs/mix-input runs/models
python -m impact_lab.mix_train runs/mix-input runs/models
& $kit -B -u impact_generate.py --out runs/impact-fresh --splits test rapid crowded --batch-size 48
if (!(Test-Path runs/impact-fresh/complete.txt)) { throw "Missing evaluation trajectories" }
python -m impact_lab.score runs/impact-fresh runs/models runs/fresh-scores
```

Contact order can change with floating-point rounding, PhysX builds or batch layout. The release uses recorded held-out trajectories so a new simulator run is optional.
