# V167 · Reconstructing poses between RGB-D observations

[Tracker](../carry_lab/rebuild.py) · [Fit and replay](../carry_lab/rebuild_fit.py) · [Historical check](../reference/carry/vision/fit.json) · [Rotation memory](CARRY_SPIN.md)

The tracker starts from the last pre-contact measurement. When an object disappears, it combines two cues. One is a decaying twist from the last visible observations, the other is the remaining fraction of the planned push applied to the predicted endpoint. Rotations use the relative rotation vector and quaternion composition. The update is bounded and never feeds a guessed pose back as a fresh measurement. Reacquisition replaces the estimate with the current filtered observation.

A recent hidden target position may serve as a velocity reference once the target reappears. For neighbors, an inferred drift of 17 mm can latch a guard that removes positive forward corrections for the rest of the stroke. The threshold drops by up to 2 mm at high event probability and memory support. The planner still sees the original visibility mask. The guard cannot add positive motion. The raw and filtered visible-pose scores remain separate.

Two coefficients per object class and motion component are fitted on genuine outages in V152 and V156. V160 selects shrinkage. In 2,856 hidden object observations in V164, average XY error fell from 1.199 to 0.719 mm compared with holding the last visible pose. XY P95 fell from 7.21 to 2.92 mm. Average angular error fell from 1.37° to 1.05°. These short sensor interruptions have a different time scale from the four-command open-loop benchmark.

Run `python -B -m carry_lab.rebuild_fit` to verify training. After scoring an independent panel, run `python -B -m carry_lab.rebuild_fit reference/carry --audit` to check the recorded guard decisions and pose reconstruction errors.
