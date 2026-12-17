# Experiment 02 · Detecting an unreliable estimate

The first experiment exposed a failure on heavier, higher-friction blocks. Its test set is now exploratory for this question. Keep the original model unchanged and reserve a new cohort for the follow-up. No first-round test row is reused.

## Two responses to distribution shift

1. **Wider training.** Train the same MLP from scratch with a budget of 384 new PhysX probes and 64 validation probes. Extend uniform randomization to 0.16–0.41 kg × 0.10–0.43. Keep seed 42 for the optimizer, all features, augmentation and epoch selection unchanged. The heavy group is now inside the wider training support. Do not call this extrapolation.
2. **Check the trajectory.** Use the original frozen network. Predict the observed probe again with the estimated parameters, using a semi-implicit Euler approximation of Coulomb sliding. Route to the numerical inverse solver only if the RMS discrepancy across the 18 observations exceeds the 95th percentile on the original 64 noisy validation probes. This rule requires no new training labels or extra pushes. The same model and cutoff are used in both engines. A low discrepancy can still hide compensating parameter errors.

## Independent comparison

Seed 20261218, with fresh IID Gaussian position noise at 0.5 mm. Draw 96 objects from the original training support, 48 from the original heavy and rough range, then 48 at 0.135–0.155 kg × 0.075–0.095. The light and slippery group lies outside both training ranges. For every object, run the original MLP, wider MLP, conditional fallback, and unconditional physics fit on the same observation. Use the three targets, reset and success criterion in [the first protocol](PROTOCOL.md). Report routing frequency, hits, and absolute errors. Run again with new MuJoCo probes from the same inputs. Only the new probe trajectory carries information about the new engine.

This is a response to an observed failure. It is not a blind replication of the original hypothesis. The fallback assumes a known force, simple friction law and known time step. A better score would not establish robustness to arbitrary contact models.
