# V12 · One pull, eight futures

[Download the offline viewer](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/joint/index.html) · [Frozen protocol](JOINT_PROTOCOL.md) · [Model weights](../reference/joint/models/) · [中文报告](README.zh-CN.md)

**Can a short observation tell us which action to take?** A 200 ms pull reveals how a panel starts moving. From that same moving state, V12 predicts two seconds under each of eight force sequences. It chooses the sequence whose predicted endpoint is closest to a target. We then look up the measured PhysX outcome for that choice. The forecasts use no observations after the initial pull.

[![Mean errors over time on the standard set and the worst decision on the reversal set](../reference/joint/results.png)](../reference/joint/shift/scores.json)

## What changed after V11

V11 fitted a mechanism and replayed a new force **from rest**. V12 keeps the velocity acquired during the probe, introduces unknown damping and compares several possible continuations. It predicts the positions of two markers on a single panel. The environment has one moving link, known tag geometry and forces applied directly at the centre of mass. The camera comparison uses tracked marker positions. There is no pixel prediction, robot grasp or physical hardware evaluation.

The [training set](../reference/joint/training/) contains 2,304 mechanisms with two continuations each. Another 144 mechanisms with four continuations each selected checkpoints. Panels come in groups of three with identical visible geometry but different hidden joints. PhysX ran at 120 Hz on CPU in Isaac Sim 6.2.0-rc.14. PyTorch 2.11.0 trained both models on an RTX 4090. We [published the frozen code, weights and protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/6f5ee0d) before generating the evaluation continuations.

| Network | What it learns | Updates | Selected by validation |
| --- | --- | ---: | ---: |
| [Action GRU](../joint_lab/gru.py) | Recurrent motion prediction from a probe embedding and the current force | 16,000 | [14,000](../reference/joint/models/gru.json) |
| [Structured model](../joint_lab/structured.py) | How to weight 15 physically possible rollouts given the same five observations | 6,000 | [1,200](../reference/joint/models/evidence.json) |

The GRU has 55,620 trainable parameters. The structured model has 1,937. It uses V11's estimate of the rail or hinge to generate [damping and mass hypotheses](../joint_lab/bank.py). A fixed dynamics solver advances each hypothesis. The network learns their relative weights by minimizing trajectory and terminal error on PhysX data. A weighted mean can depart from exact rigid geometry when plausible futures diverge. Predicting a single mean pose can also obscure uncertainty in the final choice.

## Standard test · 96 new panels

For each panel the first eight plans are candidates. A ninth, hidden plan defines the target marker positions. The model sees the target only after producing all forecasts. **Path error** is the mean distance to the reference over 40 future frames, both markers and all eight plans. **Miss** is the actual distance to the target at two seconds for the chosen plan. **Choice gap** subtracts the best available candidate's actual miss. All distances are in millimetres.

| [Method](../reference/joint/test/scores.json) | Path error | Error at 2 s | Miss | Choice gap | Within 5 mm of best |
| --- | ---: | ---: | ---: | ---: | ---: |
| V11 zero-damping estimate | 46.82 | 68.72 | 91.54 | 48.62 | 49/96 |
| Joint fit of mass and damping | 14.11 | 22.82 | 51.91 | 8.99 | 77/96 |
| Action GRU | 17.38 | 32.23 | 53.94 | 11.03 | 74/96 |
| Uniform weights | 40.04 | 58.78 | 62.27 | 19.35 | 67/96 |
| Fixed likelihood weights | 15.40 | 26.13 | 53.58 | 10.67 | 76/96 |
| **Learned weights** | **12.62** | **20.70** | **49.63** | **6.72** | **79/96** |

Choosing uniformly at random has an expected miss of 214.15 mm. Even the best of eight has a mean miss of 42.92 mm. The 5 mm criterion compares a decision to that attainable minimum. A qualifying plan can still end far from the target.

- **Action dependence.** Pair each forecast with the next plan's measured outcome, wrapping at eight. Mean path error increases from 12.62 to 133.66 mm.
- **Prediction.** Compared with fitting mass and drag jointly, V12 reduced average path error by 1.49 mm. The paired 95% interval was 0.05 to 2.93 mm across 32 resampled groups. The advantage appeared on 52 of 96 panels.
- **Decision.** The same comparison reduced the mean choice gap by 2.28 mm, with a 95% interval of −2.11 to 7.13 mm. The structured model selected the exact best plan 72 times and the joint fit did so 74 times. These trials do not establish a consistent planning advantage over a strong analytical fit.

## Where the model fails

| Additional evaluation | V11 path error | Joint fit path error | V12 path error | V12 choice gap | Within 5 mm of best |
| --- | ---: | ---: | ---: | ---: | ---: |
| [96 new panels with paired 100 ms reversals](../reference/joint/shift/scores.json) | 67.22 | 23.03 | 20.39 | 24.83 | 36/96 |
| [24 previously observed V11 camera panels](../reference/joint/camera/scores.json) | 3.67 | 4.67 | 3.78 | 0.52 | 23/24 |

**Inspect Reversals → World 004 → Plan A.** This is the largest choice gap. The predicted rotation tracks the left-hinged panel initially. After reaching the vicinity of its stop the paths diverge. At two seconds the forecast is near −74° while PhysX is near +20°. The actual miss is 255.34 mm. Plan F misses by 1.60 mm. The weighted drag in this case is 0.008 per second, versus a simulated 0.209. That mismatch is a diagnostic and does not isolate the cause of the failure. Across this split, fixed likelihood weighting achieved a smaller mean choice gap (20.95 mm) than learned weighting (24.83 mm).

**Inspect RGB-D → World 006.** The V11 camera frames show one pull. We use measured probe tracks and simulate new continuations on the same zero-damping panels. The camera input differs from the regenerated probe by an average of 0.309 mm. The specialized zero-damping V11 fit was slightly more accurate than V12 on these panels and chose the exact best plan in all 24 cases. V12 selected F instead of H in case 006. The two alternatives differ by 12.42 mm in actual miss.

## Reproduce

Python 3.12 with [analysis dependencies](../requirements.txt) can check the released arrays and decisions. Install the [training dependencies](../requirements-world.txt) for checkpoint inference and learning. The verifier automatically recomputes networks when PyTorch is available. Pass `--networks` to require it.

```powershell
python -m joint_lab.audit reference/joint --networks
python -m unittest discover -s tests -p "test_joint*.py"
python -m tools.joint_viewer reference/joint runs/v12.html
python -m tools.joint_figure reference/joint runs/v12.png
```

Open the saved HTML locally. The viewer has no network dependencies. It covers the 216 evaluated worlds and 1,728 candidate plans, excluding the hidden target-generating actions. The optional browser check uses Node, Playwright and a local Chromium installation.

```powershell
$env:CHROME_CHANNEL = "msedge"
node tests/joint_replay.cjs
```

Retrain with the public data and write to fresh directories. Each checkpoint stores its state dictionary in a compressed NumPy archive. Both training commands also accept `--device cpu`.

```powershell
python -m joint_lab.train reference/joint/training runs/gru
python -m joint_lab.structured reference/joint/training runs/evidence
```

To regenerate everything, use separate Python environments for Isaac Sim and analysis. The camera comparison also needs the V11 observation archive. Use an empty workspace under `runs` for the new evaluation. The simulator writes a completion marker after validating all branches.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = 'runs/session/joint'
& $kit -B -u joint_generate.py --splits train val --out "$dest/training"
if (!(Test-Path "$dest/training/complete.txt")) { throw "Training capture failed" }
python -m joint_lab.train "$dest/training" runs/new-gru
python -m joint_lab.structured "$dest/training" runs/new-evidence
New-Item -ItemType Directory -Path "$dest/models"
Copy-Item runs/new-gru/gru.*,runs/new-evidence/evidence.* -Destination "$dest/models"
& $kit -B -u joint_generate.py --splits test shift camera --out "$dest/evaluation"
if (!(Test-Path "$dest/evaluation/complete.txt")) { throw "Evaluation capture failed" }
New-Item -ItemType Directory -Path runs/session/motion/test
Copy-Item reference/motion/test/tracks.npz runs/session/motion/test/
Copy-Item -Recurse reference/motion/test/inputs runs/session/motion/test/
python -m joint_lab.evaluate $dest
python -m joint_lab.audit $dest --networks
python -m tools.joint_viewer $dest runs/session/viewer.html
```

For each split, `xy` is indexed by world, plan, observation (45), marker and coordinate. `actions` has 44 force vectors per plan. The first four commands correspond to the five observations in the probe. Models receive a single noisy probe shared by all plans. Each split's predictions archive includes per-world weights and six forecasts. Full training and evaluation manifests list hashes and measured differences between separately simulated prefixes.
