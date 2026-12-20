# V51 · Can a new contact model learn without forgetting?

[Active collection](CONTINUAL_EXPLORE.md) · [Training](../continual_lab/train.py) · [Planner](../continual_lab/planner.py) · [Weights](../reference/continual/learning/weights.npz) · [Training log](../reference/continual/learning/training.json)

**Replay allowed one of four sequential updates to pass both checks.** Without replay, all four updates triggered rollback. The accepted update used V49 high-friction data. Both V50 batches supplied new evidence but failed the acceptance checks. Old-task position accuracy still declined slightly within the chosen tolerance.

## What the network learns

The [loader](../continual_lab/experience.py) takes post-probe commands aimed at the target when the next target pose was visible, including missed touches. The pose label is the difference between a recorded visual observation and the controller's original pre-action forecast, expressed as translation along and across the command plus wrapped yaw.

The event classifier receives **simulator supervision during training**. For each target–neighbor pair, mark ticks with normal impulse above 10⁻⁷ N·s and count transitions into contact. An active first tick counts as one. Add both channel counts and classify the stroke as 0, 1 or 2+ onsets. Contact chatter can produce repeated onsets. The policy never receives the simulator's contact matrix or true mass and friction.

A [32-unit tanh network](../continual_lab/response.py) uses 26 features from RGB-D poses, commands, nominal forecasts, inferred material properties and the previous hand impulse. A softmax mixes three translation and yaw experts. The objective combines Huber loss in units of 4 mm and 8°, cross entropy weighted by 0.35 and a squared-weight penalty. Corrections are clipped at 4 mm per command-frame axis and 8° around the world vertical. A yaw update cannot recover roll or pitch. The [free-motion study](CONTINUAL_LONG.md) uses a separate recurrent model.

## Data separation

The [archive](../reference/continual/learning/examples.npz) holds 693 actions from 264 source episodes. Each sample keeps its source path and stroke number. The training log pins all inputs by SHA-256. Earlier paired studies supplied recordings for this new training protocol. V52 evaluates the new controller on fresh layouts.

| Role | Source | Target actions | Used for gradients |
|---|---|---:|---|
| Initial training | V46 controller in the V46 and V48 paired studies, cases 000–041 per surface | 439 | Yes |
| Old-task retention | Same studies, cases 042–051 | 113 | No |
| Update 1 | V49 low friction, active and ordinary collection | 43 | Yes |
| Update 2 | V49 high friction, active and ordinary collection | 40 | Yes |
| Update 3 | V50 low friction, active collection | 23 | Yes |
| Update 4 | V50 high friction, active collection | 14 | Yes |
| Validation | V50 fixed V46 control, four layouts per surface | 21 | No |

Training replays the batches in this order after collection. The two V49 runs per layout stay in the same batch. V49 frozen tests are excluded. V50's `test-*.npz` files guide checkpoint acceptance. V52 uses frozen weights throughout its independent tests.

## Forgetting and rollback

Both arms train for 460 Adam steps on the initial archive and propose 96 steps per new batch with fresh optimizer state, totaling 844 steps per arm. Replay replaces 24 of 32 examples per update with draws from a reservoir of 192 earlier actions. Fixed random priorities choose the reservoir. Even rejected batches can contribute future replay samples. The no-replay arm draws all 32 examples from the incoming batch.

Compare retention against **both** the archive checkpoint and the last accepted model. Reject a rise above 0.10 mm in XY error, 0.18° in mean absolute yaw error or 0.025 in multiclass Brier score. Also reject an increase in validation loss, defined as XY in mm divided by four plus yaw in degrees divided by eight plus Brier score. These are engineering tolerances. Rejection leaves all deployed network parameters intact. The constant prior for the no-event ablation uses the class counts from all gradient-eligible data with unit pseudocounts.

| Incoming data | With replay | Without replay |
|---|---|---|
| V49 low | Rejected for retention and validation | Rejected for retention and validation |
| V49 high | **Accepted** | Rejected for retention |
| V50 low | Rejected for validation | Rejected for retention and validation |
| V50 high | Rejected for retention and validation | Rejected for retention and validation |

| Check | V46 forecast | Archive model | Accepted model |
|---|---:|---:|---:|
| Old tasks, XY | 4.071 mm | 3.968 mm | 4.049 mm |
| Old tasks, yaw | 7.875° | 7.251° | 7.201° |
| Validation, XY | 4.944 mm | 4.508 mm | 4.419 mm |
| Validation, yaw | 5.771° | 5.412° | 5.306° |

The accepted model classified 17/21 validation actions correctly. A constant prediction of 2+ onsets also gets 17/21. Report class-specific recall and calibration on independent layouts before drawing conclusions.

## From predictions to motor commands

V52 applies the learned correction to V46's verified target queues. It rotates later displacements about the first predicted endpoint. The score accounts for changes in terminal distance, soft goal membership, first-step progress and repeated-contact probability near the displacement limit. The five material hypotheses and the physical veto on neighbor displacement remain intact. The network cannot recover commands pruned earlier.

A changed first command updates property inference history and the next warm start. The visual servo receives the corrected target forecast. The robot executes only the first command, measures the next RGB-D frame and plans again. Logs distinguish a change of queue from a change in the command sent to the arm. Both controllers use the same five-push budget and 7.5 or 15 Hz in-stroke visual feedback.

## Rebuild and verify

Use the analysis environment in the [contribution guide](../CONTRIBUTING.md). The first command checks gradients, data separation, rollback and action selection. The second rebuilds all examples and both networks, then checks the published arrays and log. The third writes a bundle to a new directory.

```sh
python -m unittest discover -s tests -p "test_continual_response*.py"
python -m continual_lab.train
python -m continual_lab.train --out runs/new-v51 --publish
```

The deployment bundle has SHA-256 `df1a2a086aedfe963d37f9e8afb5acc74aa836f2a3f7528fe21b5288f1ea9b82`. Compare arrays with the verifier when library versions or archive metadata differ.
