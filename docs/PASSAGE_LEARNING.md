# V45 · Learning which pushes lead to an undershoot

[Execution index](../reference/passage/learning/records.json) · [Training arrays](../reference/passage/learning/samples.npz) · [Historical scores](../reference/passage/learning/scores.json) · [Online model](../passage_lab/policy.py)

**Can a controller recognize an approach that will leave it short of the goal?** Across 377 held-out commands, the two-head model reduced terminal undershoot Brier loss from 0.19135 to 0.12749 compared with a distance, drift and budget baseline. A model trained on the same features without matched action pairs reached 0.13392. The small advantage of the pairing loss is uncertain.

## From trajectories to decisions

The [archive builder](../passage_lab/policy_data.py) reads 568 simulated Franka trajectories on 284 distinct layouts. These include 96 executions from [V38](SEQUENCE.md), 168 from [V40](HORIZON.md), 256 from [V42](REFINE.md) and 48 from [V44](STEER.md). The original three- or five-push budget includes the probe. We keep all controllers and actions from a given layout in the same partition. The V46 experiments are absent from fitting, calibration and selection.

| Partition | Layouts | Episodes | Joint passes | Episodes ending short | Eligible post-probe decisions | Matched pairs |
|---|---:|---:|---:|---:|---:|---:|
| Train | 196 | 360 | 133 | 122 | 1,130 | 219 |
| Validation | 44 | 96 | 40 | 37 | 319 | 75 |
| Historical test | 44 | 112 | 44 | 44 | 377 | 87 |

V38 supplies training records. V40 and V42 retain their [V43 layout partitions](../steer_lab/viability_fit.py). V42's ablation block joins validation and the V44 pilot joins the historical test. These layouts were used in earlier publications. The historical test measures how a newly fitted score transfers to those logs. The recording policies, dynamic predictors and observation rates vary across archives.

For each executed command after the probe we read the last RGB-D pose, the initial RGB-D pose, the command, the saved first nominal endpoint forecast and the layout recovered from the canonical scan. Later commands in the queue supply no examples. We exclude decisions after the first measured displacement breach since the joint outcome is already decided. The stroke causing the first breach remains in the archive. Two labels describe the end of the actual episode.

* **Joint success** requires a final planar miss of at most 10 mm and displacement of each neighbor at most 20 mm from its settled reset center throughout the 240 Hz record.
* **Undershoot** requires more than 10 mm remaining along the original reset-to-goal unit vector. It can occur together with a displacement breach. A pure sideways miss or overshoot can fail without meeting this label.

## Policy update

The [fitter](../passage_lab/policy_fit.py) combines regularized logistic regression on executed decisions with a Bradley–Terry loss for contrasting actions. Two decisions can form a pair only when they share a reset and stroke index, every scanned center is within 3 mm in XY, every yaw differs by at most 5°, and the Euclidean separation of the two command vectors in start and end XY is at least 3 mm. For each head, a pair contributes only when its outcomes differ. Training contains 39 such joint comparisons and 63 undershoot comparisons.

Each head minimizes the summed binary log loss on decisions plus four times the pair loss and a quadratic weight penalty. Training-set normalization clips each feature to 3.5 standard deviations. The validation Brier score selects the penalty from 4, 16 and 64. A separate regularized affine logit calibration uses only the validation partition. The 34 features include progress, remaining travel, lateral offset, support extents of the scanned shapes, relative yaw, changes in neighboring poses, contact lever arm and movement direction.

The controller scores the first contact using the central material forecast. Its additive cost in millimeters is

```text
16 × (0.5 − predicted joint success) + 8 × (predicted undershoot − 0.5)
```

The correction is bounded to ±12 mm and divided by four on the last stroke. A lower score favors the action. The physics model still checks the whole sequence under multiple material hypotheses. The learned cost cannot waive a displacement constraint. Training pairs approximate alternative actions from nearby states. Later actions and physical responses can differ, so the log comparison alone cannot establish the causal effect of a command.

## Historical checks

| Held-out actions | Joint Brier ↓ | Joint AUC ↑ | Undershoot Brier ↓ | Undershoot AUC ↑ |
|---|---:|---:|---:|---:|
| Distance, drift and budget | 0.15157 | 0.829 | 0.19135 | 0.770 |
| All features, no pair loss | **0.12694** | **0.906** | 0.13392 | 0.887 |
| V45 with pairs | 0.13338 | 0.895 | **0.12749** | **0.898** |

The V45 model predicted 43.1% mean joint success against 36.3% observed across actions. Its mean predicted undershoot rate was 40.1% against 40.6% observed. Among the matched pairs with discordant outcomes, the model ranked 10/16 joint outcomes and 11/17 undershoots correctly. A prediction describes the continuation of the historical controller from the proposed action. This differs from an estimate under a new policy.

We used 5,000 layout bootstrap draws with seed 45088, retaining all decisions from every sampled reset. Relative to the distance baseline, paired Brier reductions were 0.01819 (95% interval −0.02101 to 0.05830) for joint success and 0.06386 (0.02922 to 0.10166) for undershoot. Relative to the full model without pair loss, the reductions were −0.00644 (−0.01576 to 0.00274) and 0.00643 (−0.00313 to 0.01573) respectively.

## Frozen transfer to 104 new layouts

The [transfer audit](../reference/passage/learning/transfer.json) compared the three scores on the same 396 eligible V38 actions after the probe. The labels describe how V38 finished from those decisions. A smaller Brier score means smaller squared probability error.

| Predictor | Joint success | Undershoot |
|---|---:|---:|
| Distance, drift and budget | 0.17924 | 0.17063 |
| All features, no pair loss | **0.16532** | **0.13792** |
| V45 with pairs | 0.17711 | 0.13964 |

V45 reduced undershoot Brier loss by 0.03100 against the simple baseline (95% layout interval 0.00339 to 0.05812). The interval for its joint success reduction included zero. Against the same features without the pair loss, V45 increased joint loss by 0.01179 (0.00489 to 0.01885) and the undershoot difference was inconclusive. A future trial should compare the simpler all-feature model online. We kept the paired version frozen for all [V46 trials](PASSAGE.md).

## Reproduction

From the repository root with the project Python environment, the first two commands check the feature extraction, group separation, retraining and saved weights. The third command checks the [frozen transfer audit](../passage_lab/policy_transfer.py) on the same V38 actions across the new paired layouts. It reconstructs the input poses from the camera frames. The action-level analysis excludes post-breach decisions. The independent closed-loop scoring includes every scheduled episode.

```powershell
python -m unittest discover -s tests -p 'test_passage_policy*.py'
python -m passage_lab.policy_fit reference/passage/learning
python -m passage_lab.policy_transfer reference/passage
```

For a fresh run, use `python -m passage_lab.policy_fit runs/passage-new/learning --publish`. After collecting both groups under `runs/passage-new/paired`, run `python -m passage_lab.policy_transfer runs/passage-new --publish` to write the new transfer scores. The audit restores both controls from the historical arrays and checks the weight hash in the recording manifest.
