# V12 · Action-conditioned forecasting and planning

**Question.** After a common 200 ms probe, can a model predict the next two seconds under several possible forces and select a useful plan? Commit the training data, both trained networks, validation traces, scoring rules, seeds and simulation code before generating the test futures. Select the structured model for the primary comparison using validation trajectory error.

## Data and information boundary

A panel travels on a rail (±410 mm) or a left or right vertical hinge (±115°). Triplets share visible geometry. Each has an independent mass, guide and damping. The [generator](../joint_lab/protocol.py) draws mass from 0.80–1.72 kg. A fifth of mechanisms in expectation have zero drag and the others have a coefficient in 0.15–3.2 per second. PhysX applies it to both linear and angular velocity. Use Isaac Sim's headless CPU PhysX engine with gravity and the V11 geometry, panel collider and tag offsets.

All branches for one world start at rest with the same 3.6 N pull along −Y applied at the centre of mass. Five pairs of XY measurements arrive every 50 ms, including rest. There is **no reset at 200 ms**. Continue each branch at 120 Hz for another 240 steps. The predictor observes one common probe per world and the candidate forces. Its outputs are two planar marker positions every six physics steps. It receives no future observations, mechanism labels, mass, damping, terminal target or task score. Each recorded rollout is a separate simulation of the shared prefix plus its continuation. Reject a prefix discrepancy over 0.1 mm.

| Split | Groups | Worlds | Branches per world | Purpose |
| --- | ---: | ---: | ---: | --- |
| train | 768 | 2,304 | 2 | Fit networks |
| val | 48 | 144 | 4 | Choose checkpoints |
| test | 32 | 96 | 9 | Primary held-out mechanisms and commands |
| shift | 32 | 96 | 9 | Stronger forces with rapid sign reversals |
| camera | 8 | 24 | 9 | Transfer from previously recorded V11 probes |

All splits use different seeds. Camera reuses the published V11 test panels with zero damping and their measured RGB-D marker inputs. Only the force continuations are new for those panels. Training uses simulated marker positions with additive noise. Validation, test and shift get independent Gaussian noise of 0.30 mm per XY coordinate of each input marker. Noise is shared across branches. The camera split receives the V11 tracker output in place of synthetic noise. Evaluation targets always use the simulator poses.

Standard continuations sample ten independent 200 ms pulses. Each component is uniform in ±4 N. A pulse is set to zero with probability 0.15. Shift uses ten pairs of opposite 100 ms pulses with components uniform in ±5.5 N. Plans are drawn independently of hidden parameters. No data are filtered by success, contact or the amount of motion.

## Frozen predictors

- **V11.** Infer joint geometry and mass once, assume zero drag and continue with hard joint stops. This is the V11 inverse estimate with a new rollout integrator.
- **Joint fit.** Use the same geometry, jointly refit mass and damping with bounded nonlinear least squares, then advance the same dynamics. This is the primary analytical comparator.
- **Action GRU.** Encode span and observed displacements into a 96-dimensional state. Recurrently update it using the current force and probe context, predicting both tag positions relative to rest. Optimize displacement and velocity losses on all 40 steps without teacher forcing. Each sampled probe receives noise with standard deviation uniform in 0–0.55 mm.
- **Structured model.** Estimate the guide from the prefix. For each of 15 damping values between 0 and 3.5 per second, fit a compatible mass by projecting measured motion onto the guide and iterating a centred, unit-mass response four times. The [hypotheses](../joint_lab/bank.py) evolve with a fixed semi-implicit solver, action-dependent torque and ideal inelastic joint stops. The [learned network](../joint_lab/structured.py) maps probe residuals, fitted mass, drag, zero-drag flag and inferred guide family to weights shared across all plans and times. Train the weighted mean trajectory against PhysX with mean distance plus 0.15 times terminal distance. Use five probe noise realizations per training world with standard deviation uniform in 0.15–0.45 mm. This mean may violate exact rigid geometry when hypotheses disagree.
- **Weight ablations.** Use the same trajectories with uniform weights or fixed Gaussian likelihood weights from the centred residuals at 0.30 mm noise. Also rotate the eight structured forecasts by one slot at scoring to check whether pairing the right action with its outcome matters.

Validation-selected mean error in millimetres was 58.053 for V11, 18.364 for joint fit, 18.364 for the GRU, 36.694 for uniform weighting, 16.763 for likelihood and 14.766 for learned weighting. [GRU history](../reference/joint/models/gru.json) and [structured history](../reference/joint/models/evidence.json) record checkpoint selection. No simulator parameter labels enter the training losses.

## Evaluation

1. Predict plans 0–7. Compute mean Euclidean marker error (ADE) over two tags, 40 times and all eight plans, then average equally over worlds. Also report the final-step error and time curve. All distances are millimetres.
2. Use the ninth continuation's final two positions as the desired pose. Its actions and trajectory are excluded from the model input. Select the candidate with the smallest predicted final mean distance to the two target markers, breaking ties by lowest index. No control updates occur during execution.
3. Report the selected plan's actual terminal miss, the oracle minimum, the exact uniform-random expectation and regret (actual miss minus oracle). Count choices within 5 mm of the oracle cost. This last criterion measures decision quality, not absolute arrival precision.
4. For paired differences in ADE and regret use 10,000 bootstrap resamples of entire three-world groups, seed 12199, with percentile 95% intervals. Positive differences favour the structured model. Keep all three evaluation splits separate. Test is primary. Shift and camera examine transfer.

This is a state-level model of a single moving panel with known tag geometry and direct external forces. It does not predict RGB pixels, control a gripper, observe collisions with loose objects or reconstruct arbitrary furniture.
