# V39 · Learning from completed and imagined pushes

**On 63 held-out decisions, the event model reduced peak-breach Brier loss from 0.12163 to 0.09864. Terminal utility error and binned calibration error both increased.** This study scores forecasts on previously executed actions. It cannot measure the effect of using the critic to select a different action. That requires the separate V40 closed-loop trials.

## Which experience entered training?

We used 168 local Isaac Sim episodes. The [V36 archive](REACH.md) contributes 72 episodes across its primary, confirmation and rotated layouts, excluding the V34 controller. The [V38 recordings](../reference/sequence/) contribute all 96 paired executions, including the longer budget. Every policy on a given reset stays in the same partition. Within each study and friction group, indices 0–3 train, low 4 and high 5 validate, and low 5 and high 4 test. No V40 execution enters the fit. These splits evaluate unseen layouts within familiar object families.

| Partition | Layouts | Episodes | Joint successes | Post-probe actions | Pair contacts | Peak breaches | Extra model transitions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 48 | 112 | 28 | 249 | 209 | 60 | 10,126 |
| Validation | 12 | 28 | 9 | 64 | 53 | 17 | 0 |
| Test | 12 | 28 | 5 | 63 | 50 | 14 | 0 |

The [label builder](../horizon_lab/experience.py) reads every physics tick from the start to the end of a stroke. A breach occurs when either neighbor moves more than 20 mm in XY from its own reset center at any tick. An episode succeeds if no stroke, including the common probe, breaches and the target finishes within 10 mm. A separate event label records any inter-object normal impulse above 10⁻⁷ N s during the stroke. A contact can be harmless. One training breach had recovered by the next endpoint. No such recoveries occurred in validation or test, limiting the evidence for transient-risk detection.

## Causal inputs and decisions

The [deployed critic](../horizon_lab/critic.py) reads the current and reset RGB-D poses, remaining budget, goal, completed action history, first proposed command and its central material forecast. It never sees simulator labels or later commands and states in the queue. The simulator's full traces supply supervision only. The critic uses 42 V36 features plus the normalized remaining horizon and 12 event features. These summarize the last hand impulse, earlier observed neighbor motion, predicted turns, closest approach under linear interpolation, drift change and clearance to the displacement threshold.

The 55 → 48 → 32 → 3 SiLU network estimates action value, a correction to the peak-breach logit and an auxiliary pair-contact logit. The starting risk logit is the larger of current and predicted next-endpoint displacement, minus 20 mm, divided by 4 mm. The input displacement is clipped at 60 mm. A bounded correction of up to ±1.5 logit units and a regularized validation-only Platt fit produce the probability. The no-event control zeros the 12 extra inputs and disables the contact loss. This comparison changes both components together. Both models retain the original V36 motion and orientation features.

For [online scoring](../horizon_lab/planner.py), larger Q is better and Q is clipped to ±1.25. The cost includes −6 mm × Q + 7 mm × breach probability. The probability refers to peak displacement over the **next** stroke alone. The planner separately checks its physical forecasts over the whole sequence.

## Counterfactual actions and Bellman updates

The [replay index](../reference/horizon/learning/replay.json) links the paired source archives to the [training arrays](../reference/horizon/learning/replay.npz). At training decisions with one or two strokes remaining, up to 12 new contacts are sampled from the scanned geometry. The two-stroke search includes bypass and neighbor-first approaches. Each simulated first action can produce up to six children. The frozen native V33 model and V35 recurrent correction use the logged causal material posterior. The missing hand impulse on an imagined transition is set to zero. Simulated endpoints approximate peak displacement for value rewards. **Only executed actions supervise the peak and contact classifiers.** One of 607,560 generator ticks did not converge and was retained.

The terminal reward gives a 0.60 bonus for joint success and a distance bonus of 0.45 exp(−miss / 21 mm). It subtracts 0.24 times normalized miss, 0.12 times normalized peak displacement and 0.34 for any breach so far. Normalization saturates at 85 mm and 25 mm. Intermediate rewards penalize another step, current miss, peak displacement and a breach in that stroke. Early stops end the observed episode.

The [offline learner](../horizon_lab/learn.py) uses 400 terminal warmup steps, then Double Q backups every 100 updates with discount 0.96. The online model chooses among available successor actions and a lagged model supplies their value. When no alternative was generated the backup uses the recorded successor. Each batch contains 64 measured and 128 imagined transitions. AdamW minimizes smooth L1 value loss plus 0.32 times breach cross-entropy and, for the event model, 0.10 times contact cross-entropy. Both runs took 4,800 updates. Validation selected [step 600](../reference/horizon/learning/weights.json) for the event model and [step 1,600](../reference/horizon/learning/no_event.json) for the control using terminal utility MAE plus pre-calibration Brier loss. Both checkpoints were saved before scoring the test set.

## Held-out results

| Model | Terminal utility MAE | Raw risk Brier | Calibrated Brier | Calibrated ECE |
|---|---:|---:|---:|---:|
| No event features or auxiliary loss | 0.23211 | 0.13468 | 0.12163 | 0.11889 |
| Event model | 0.23538 | 0.10184 | 0.09864 | 0.13194 |

The [action-level results](../reference/horizon/learning/scores.json) cover 28 terminal utilities and 63 risk outcomes. The uncorrected sigmoid prior scores 0.11147 Brier, and a binary threshold scores 0.15873. The event model predicts 26.95% mean risk versus 22.22% observed. Its ten-bin expected calibration error rose from 0.09726 before scaling to 0.13194 afterward. Lower Brier loss does not guarantee better reliability in each bin.

The [paired audit](../reference/horizon/learning/paired.json) resamples 12 whole test layouts 5,000 times, preserving all policies and strokes within each sampled layout. The Brier reduction is 0.02299 with a percentile 95% interval of [0.00007, 0.05254]. The corresponding terminal utility error reduction is −0.00327 with interval [−0.04621, 0.04255]. The small number of independent layouts and the near-zero lower bound warrant caution.

## Reproduce

Use the project world-model environment and g++ for full regeneration. The second command rechecks physical outcomes independently of the training labels. The third also rebuilds the counterfactual tree and refits both models.

```powershell
python -m horizon_lab.learn reference/horizon/learning
python -m horizon_lab.critic_audit reference/horizon/learning
python -m horizon_lab.learn reference/horizon/learning --full
python -m unittest discover -s tests -p test_horizon_critic.py
```

To build a separate archive, run both modules with `--publish` in the order shown against the same new destination under `runs/`.
