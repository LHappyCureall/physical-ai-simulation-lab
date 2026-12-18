# V16 · Evaluation plan

The V16 checkpoint, shapes, sensors and three controllers are fixed before generating test recordings. The common initial scene state is known for the free-motion prediction task. The simulated Franka receives a goal and camera images. Simulator telemetry is reserved for scoring the robot.

## Split by shape

Enumerate asymmetric connected planar compounds made of five to seven 26 mm tiles extruded to 32 mm. Discard symmetric shapes and deduplicate the remaining 71 by all eight rotations and reflections of the square grid. Sample 62 training geometries. Reserve three for validation (IDs 11, 3, 39), three for the primary test and the arm (9, 4, 36) and three more for long trials (16, 1, 33). Hold thickness, mass by paint, and material fixed. The observer knows tile pitch and thickness. A separated, upright, zero-yaw scan provides the actual shapes. Solid yellow, red and green distinguish the pieces. There are no coordinate textures or object fiducials.

## One predictor

Use a single GRU with a common initial encoder and SE(3) decoder. Every optimization step uses both 12-second force-conditioned trajectories and one-second paddle trajectories. Select the lowest validation mean position error in mm plus 0.6 times the mean angle in degrees plus four times the paddle target endpoint error in mm. The published checkpoint contains all weights. The planner predicts one-second outcomes using those same weights.

## Collision evaluation

* Sample simulator states at 120 Hz. Score 10 Hz pose forecasts from the supplied initial state and known upcoming external commands on 128 new 12-second worlds and eight separate 24-second worlds. Include position, shortest rotation angle, final error and the first second after a second impact. Use V15's scene-wide impulse threshold of 0.001 N s, at least 100 ms of quiet and a complete ten-sample window.
* Capture the first eight worlds in each split. The camera renders known simulator trajectories in a separate pass. The inputs are only unmarked RGB and calibrated optical depth. A three-image burst at ticks 24k minus 3, minus 1 and 24k gives a pose and a backward velocity estimate. Omit any unreliable full-scene update. Score the previous forecast at the observation time, then restart. Compare 1 Hz using every fifth burst, 5 Hz using all bursts, an uncorrected predictor and an exact 5 Hz simulator diagnostic on the same worlds. Include persistence between accepted 5 Hz images. Translate predicted shapes inside the workspace without changing their angles. Retain all worlds.
* Score all 288 held-out kinematic paddle trials separately from the robot. Compare supplying the true action against holding still and supplying the previous trial's command cyclically.

## Robot evaluation

Use all twelve V15 test layout seeds with the new shapes. Use three policies with the same initial camera, predictor, beam search and budget of three strokes. Open keeps the initial queue. Closed replaces it after each new image. Guarded compares new sequences with the remaining queue under seven perturbations of target position or yaw. Require an improvement over the incumbent of 3.175 mm per remaining stroke. This threshold is based on the 6.35 mm validation endpoint error. A preliminary fixed 3 mm margin was tried on four development layouts. The final margin was chosen before the test.

Measure the target centroid's final XY miss. Keep stops and detection failures at the last observed physical state. Record every paired difference, regressions exceeding 5 mm, the worst loss, and means with paired 95% bootstrap intervals (5,000 draws, seed 15137). Check initial command agreement and retained commands. Reconstruct actions from images before evaluating recorded states and contacts. An average gain alone is insufficient evidence of fewer regressions.
