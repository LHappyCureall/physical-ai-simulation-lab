# V35–V36 · Planning the next contact and learning from executed pushes

[中文摘要](README.zh-CN.md) · [Main video](../reference/reach/franka.mp4) · [Rotated layout video](../reference/reach/lateral.mp4) · [Download interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/reach/replay.html) · [All scores](../reference/reach/scores/)

**The robot can now approach from the side, reverse and plan around a neighbor. Joint success is still low.** Across 24 ordinary layouts V36 Full passed 3 and V34 passed 1. The improvement comes entirely from the replication. On a separate rotated task, Full made much more progress toward the target but moved neighbors too far in eight layouts.

These are local Isaac Sim 6.2.0-rc.14 experiments with a joint-driven Franka Panda, an axis-aligned paddle, a simulated RGB-D camera and three irregular objects. No physical robot or real-world measurements are involved. The [replay](../tools/reach_replay.py) displays 430 camera frames from all 108 episodes. Save the HTML and open it locally. Each forecast and command is aligned with the following observation.

[![Franka camera sequence, placement errors and displacement limits](../reference/reach/franka.png)](../reference/reach/scores/robot.json)

## What counted as success

Every policy receives the same initial probe policy and a total budget of three pushes. The final target center must be within **10 mm** of the XY goal. Both neighbors must stay within **20 mm** of their own reset locations at **every push endpoint**. The separate peak check uses all physics ticks. Both definitions gave the same success counts in these studies. We retained missed targets, premature stops and all solver failures.

Each block contains six low-friction and six high-friction layouts. Target friction is 0.187 or 0.477 and mass ranges from 0.132 to 0.318 kg. Poses, goals and masses are paired by layout. The initial scan estimates tile offsets from separated objects. Later observations supply poses and one scalar hand impulse per completed push. Material estimates come from push history. PhysX states supply evaluation labels only during the new controller trials.

### Primary comparison

[48 executions](../reference/reach/scores/robot.json) use seeds 36062 and 36063. The first push is common. Each subsequent search chooses a full sequence, executes its first push, measures the result and plans again. Distances below are means over layouts. Drift is the largest displacement across both neighbors and all endpoints in a layout.

| Policy | Miss mm | Drift mm | Target ≤10 mm | Drift >20 mm | Joint success | Median / p95 / max ms |
|---|---:|---:|---:|---:|---:|---:|
| V34 Full | 24.22 | 20.99 | 1/12 | 5/12 | 0/12 | 28.16 / 39.50 / 50.15 |
| V35 Reach | 10.39 | 29.34 | 8/12 | 9/12 | 2/12 | 66.89 / 83.53 / 90.39 |
| V36 Value | 11.04 | 29.76 | 6/12 | 10/12 | 0/12 | 67.57 / 85.81 / 100.95 |
| V36 Full | 15.55 | 26.21 | 3/12 | 6/12 | 0/12 | 66.57 / 88.15 / 90.29 |

Reach disables both learned ranking terms. Value adds the action value, and Full also adds the predicted probability of a neighbor violation. The three policies share the residual model and search code. Changing a score can change which actions receive expensive verification, along with later observations and available contacts. The comparison with V34 also changes the candidate generator and the dynamics correction. It cannot isolate one of those changes.

### Independent repeat

[24 executions](../reference/reach/scores/confirm.json) use seeds 36072 and 36073. All model weights and ranking coefficients were kept fixed.

| Policy | Miss mm | Drift mm | Drift breaches | Joint success | Median / p95 / max ms |
|---|---:|---:|---:|---:|---:|
| V34 Full | 18.49 | 23.38 | 8/12 | 1/12 | 24.16 / 38.41 / 40.10 |
| V36 Full | 20.87 | 15.83 | 3/12 | 3/12 | 67.46 / 83.73 / 87.49 |

V36 reduced mean maximum neighbor displacement by 7.55 mm on this block with a paired 95% interval of [4.29, 10.59] mm, while mean target miss increased 2.37 mm. The primary block had the opposite trade-off. Intervals use 5,000 paired resamples within each study.

[Pooling only ordinary layouts](../reference/reach/scores/summary.json), V34 and V36 had mean misses of 21.35 and 18.21 mm, mean drift of 22.19 and 21.02 mm, and 13 and 9 breaches. One layout passed with both controllers, two passed only with Full, none passed only with V34 and 21 failed with both. The two-sided exact McNemar p-value is 0.50. This sample does not establish a reliable increase in success. Reach and Value were absent from the repeat.

The [failure analysis](../reach_lab/audit.py) uses the central material prediction for the last stroke. Of Full's 21 ordinary failures, one had already exceeded the limit, 16 had no predicted hit in the final reviewed set and four missed despite a selected prediction meeting both limits. A predicted miss does not prove the task was geometrically impossible. Early search can discard good contacts. Future work should test whether deliberately changing the **orientation** of a neighbor can open space while its center stays within the displacement budget.

### Rotated layouts

[36 additional executions](../reference/reach/scores/lateral.json) use fresh seeds 36082 and 36083. A rigid ±52° rotation moves each goal, initial center and yaw together. The target starts at a lateral offset of ∓30 mm to fit the workspace. This preserves all relative distances of the newly sampled scene. The robot base, paddle orientation and camera stay fixed. Results are reported separately because the forward-biased V34 policy has limited access to these directions.

| Policy | Miss mm | Drift mm | Drift breaches | Joint success | Executed side / reverse pushes | Max ms |
|---|---:|---:|---:|---:|---:|---:|
| V34 Full | 101.29 | 0.00 | 0/12 | 0/12 | 0 / 0 | 29.84 |
| V35 Reach | 10.20 | 24.34 | 9/12 | 2/12 | 15 / 0 | 85.47 |
| V36 Full | 12.53 | 22.25 | 8/12 | 2/12 | 13 / 2 | 85.55 |

The [scorer](../reach_lab/arm_score.py) measures actual movement between the start and end of the push phase. Angles within 15° of +X count as forward, angles above 15° and below 60° as oblique, angles from 60° up to 120° as side, and angles at or above 120° as reverse. V34 stopped early twice. Full used six planned detours in this study and nine in the primary study. A detour is a two-stage forecast whose intermediate target center deviates more than 10 mm from the straight line, away from the neighbor closest to the goal. This label describes the planned path.

## V35 contact reachability and dynamics

The [contact screen](../reach_lab/contact.py) casts rays through scanned box tiles. For a translating paddle and each yawed square it intersects four separating-axis slabs to find the first contact distance. A valid command has a clear descent, at least 3 mm of initial clearance, a target-first stroke and no direct strike on the stationary neighbors along the proposed sweep. It enforces the tabletop workspace and stroke length. This planar geometric test approximates contact access. Inverse kinematics and contacts induced by moving objects still require execution checks.

The [planner](../reach_lab/planner.py) searches up to 52 initial approaches for a two-push horizon. A nominal 6-DOF simulation predicts intermediate translation, attitude and neighbor movement. A tile overlap test asks what would happen if the target reached the goal at that attitude. Progress, lateral clearance, depth of predicted overlap and optional value terms select seven diverse parents. A bypass is reserved when available. The planner casts up to nine new contact rays per forecast. The terminal search uses up to 91 rays, a reachable continuation and local variants including earlier release and a 7 mm offset inside the goal region.

Each stage ranks the nominal predictions and verifies up to six finalists over five material hypotheses using the [V33 contact and spin networks](../reference/fidelity/model/weights.npz) and [V34 parallel implicit solver](../fidelity_lab/contact.cpp). The physical cost includes soft penalties around both tolerances and a worst-case displacement penalty. The value term subtracts 0.013 m times Q and the risk term adds 0.009 m times the next-endpoint breach probability. The planner keeps the actual push within a three-stroke episode. It can stop when the observed target error is ≤9.5 mm or no admissible first contact is found.

### Learning from V34 executions

The [96 previous episodes](../reference/fidelity/) belong to 36 layouts. We partitioned whole layouts including all their policies into 24 training, six validation and six held-out layouts, giving 64, 16 and 16 episodes. For each old cohort and friction level, layouts 0–3 train the models. Validation uses low 4 and high 5. Testing uses low 5 and high 4. The new Franka scenes do not enter any training or selection.

The [recurrent residual](../reach_lab/residual.py) corrects XY and yaw at stroke endpoints. It carries the previous correction while the rigid solver advances its own uncorrected physical state. It suppresses new corrections for strongly transverse or reverse pushes outside training support. The forward model stays frozen. The training horizon here is two post-probe actions, distinct from the earlier [84 s open-loop study](FIDELITY.md).

Two [2,400-update runs](../reference/reach/residual/train.json) compare single-stroke training with an equal mixture of single and recursive two-stroke losses. Validation selected update 700 with correction scale 0.75 for the recursive model and update 600 with scale 0.5 for the control. The deployed correction is bounded by 4.5 mm per XY coordinate and 4.5° in yaw.

| [Held-out execution replay](../reference/reach/residual/test.json) | One-step target mm | Two-step target mm | Two-step target yaw ° | Two-step neighbor mm |
|---|---:|---:|---:|---:|
| Frozen contact model | 4.62 | 6.20 | 8.82 | 3.12 |
| Single-step training | 3.79 | 5.98 | 8.85 | 2.98 |
| Recursive training | 3.89 | 6.47 | 8.33 | 3.12 |

The recursive model improved two-step yaw and lost some position accuracy. The paired intervals for the single-step target gain and two-step yaw gain both include zero. The test results did not change which model was deployed.

## V36 offline reinforcement learning

The [experience builder](../reach_lab/experience.py) replays 192 post-probe decisions and augments **training layouts only** with 10,752 model-generated decisions and 832 hindsight terminal examples. None of the 64 original training episodes achieved joint success. Hindsight changes the training goal at a terminal transition. Those labels stay out of Bellman backups and all physical success counts. The simulator and the learned world model can disagree about the same stroke.

A [42→64→48→2 network](../reach_lab/value.py) estimates action value and the probability that either neighbor will be more than 20 mm from reset after the next push. Features include the current observation, reset, goal, remaining horizon, action and central material forecast. Training uses raw V33 predictions. Live inference uses residual-corrected V35 predictions, introducing some distribution shift. The probability estimates a displacement violation. A contact without excessive motion can be harmless under this task definition.

The [learner](../reach_lab/learn.py) uses 400 terminal warmup updates followed by Double Q backups with discount 0.96. The online network selects among successor actions and a lagged target network evaluates the selected action. The target updates every 100 steps. The reward combines progress, terminal placement, prior breaches and neighbor displacement. A smooth L1 action-value loss is combined with 0.35 times the binary cross-entropy for risk. AdamW takes 6,400 steps per run with batches of 192. The logged-only control uses the recorded successor. The model-based run adds simulated branches and hindsight. The comparison cannot separate these two additions.

Validation selected steps 4,600 and 600 for model-based and logged-only training, respectively, then fit a regularized probability calibration. The [held-out results](../reference/reach/learning/scores.json) compare 16 terminal returns and 32 risk labels with 11 breaches. Lower is better for both metrics.

| Training | Terminal utility MAE | Calibrated risk Brier |
|---|---:|---:|
| Logged actions only | 0.16550 | 0.00635 |
| Model-based Double Q | 0.08379 | 0.05080 |

The physical model's binary threshold had a Brier score of 0.03125. Better terminal utility prediction did not yield better risk calibration. Full uses risk as a soft preference and provides no safety guarantee. New controller trials provide evaluation data and are excluded from the offline fits.

## Timing and audit

The [timing and outcome summary](../reference/reach/scores/summary.json) includes 214 post-probe searches, two stop decisions and 108 common probes. All searches finished within the 200 ms planning budget. Median / p95 / maximum across searches were **56.01 / 83.76 / 100.95 ms**. Full's 48 ordinary searches took 67.18 / 87.46 / 90.29 ms. Times include material updates, planner search, contact solves, neural inference and construction of the decision trace. The V34 baseline synchronizes CUDA before returning. V35 and V36 run the contact batches on six CPU workers and use NumPy for online inference. CPU training and native inference keep the GPU available for rendering.

Initialization, camera processing and joint motion are separate. Startup warmup took 609–755 ms with compiled contact code. These times describe one host with an RTX 4090 and carry no hard deadline guarantee. The online solvers reported three unconverged ticks in 1,794,960, with a worst final residual of 0.01237. The experience generator separately reported three in 1,301,760. All were retained. All 1,290 expected camera poses were recovered across the three studies.

### Verify the public run

Python 3.12, [world-model requirements](../requirements-world.txt), PyTorch 2.11.0+cu128 and a C++17 g++ compiler on PATH were used. A locally built native library lives under the ignored runs directory. It is rebuilt from source. The [audit](../reach_lab/audit.py) checks 245 fingerprints, selected checkpoints, archived RGB-D decisions, solver counts and scores. The default CPU path checks recorded V34 proposals and regenerates new decisions. Add `--full` for experience generation and retraining, and `--gpu` to rerun V34 CUDA optimization. Timings always refer to the original executions. Numerical branching and exact iteration counts may vary with compiler, device and library versions.

```powershell
python -m unittest discover -s tests
python -m reach_lab.audit reference/reach --full --gpu
python -m tools.reach_figure reference/reach
python -m tools.reach_replay reference/reach
```

### Collect and score fresh trials

Keep the earlier reference archives, particularly V34, available. Use a fresh destination with local Panda assets, Isaac Sim and a CUDA-enabled PyTorch environment. The archive scorer writes new results only when the destination lacks a published manifest.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/reach-new'
python -m reach_lab.residual_train "$dest/residual"
python -m reach_lab.residual_audit "$dest/residual" --publish
python -m reach_lab.learn train "$dest/learning"
$model = "$dest/learning/weights.npz"
foreach ($split in 'low','high') {
    $extra = @()
    if ($split -eq 'low') { $extra = @('--studio') }
    & $kit -B -u "$PWD/reach_franka.py" --out "$dest/robot/$split" --model $model --split $split --renders 6 @extra
    & $kit -B -u "$PWD/reach_franka.py" --out "$dest/confirm/$split" --model $model --split $split --renders 6 --confirm
    & $kit -B -u "$PWD/reach_lateral.py" --out "$dest/lateral/$split" --model $model --split $split --renders 6 @extra
}
python -m reach_lab.audit "$dest" --publish --gpu
python -m reach_lab.audit "$dest"
python -m tools.reach_figure "$dest"
python -m tools.reach_replay "$dest"
foreach ($block in 'robot','lateral') {
    $movie = if ($block -eq 'robot') { 'franka' } else { 'lateral' }
    ffmpeg -framerate 15 -i "$dest/$block/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/$movie.mp4"
}
```
