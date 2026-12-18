# V11 · Hidden joints and mass

A closed panel might slide, pivot on its left or pivot on its right. A known force at the centre of mass makes those alternatives observable. The challenge is to infer the hidden mechanism, export a runnable USD and predict the effect of a **different** force. It extends V10, where the evaluator supplied the mechanism. This is an independent, planar identification experiment.

## Before acquiring the test data

- Use the six development panels to check rendering, calibration, fitting and grading. Lock the code, seed, windows and scoring rules before capturing the other 24 panels. Keep every trial, including abstentions, and report both splits separately.
- [Generator](../scene_lab/motion_protocol.py) seeds 411021 and 411129 generate two and eight independent groups respectively. Each group has three mechanisms with the same visible shape, rest pose and marker placement. Width is 320–460 mm. A hidden rail is tilted 0.10–0.31 radians to either side of the panel normal, or a vertical hinge pin is 10–55 mm in from either edge. The moving mass is sampled independently in 0.85–1.65 kg.
- All apparatus uses a uniform rectangular collider, 22 mm thick and 280 mm tall. The frame, handle and tags are visual. The body is constrained by a single frictionless planar guide. The broad safety limits are ±410 mm or ±115°. The world has gravity. There is no knob grasp, cabinet contact or motor target. Width, centre, yaw, mass, guide type and guide location are hidden from the estimator.
- Each closed panel gets a 3.6 N pull along world −Y at its mass centre for 24 physics steps at 120 Hz. Five pause-and-render RTX observations at 0, 50, 100, 150 and 200 ms include 480 × 320 RGB, axial depth at 0.1 mm per count and calibrated K and T in the bench frame. No simulator state enters the fit. Input and evaluation directories are separate by convention. The public answers and generator allow reproduction.

## From measurements to a model

1. [Detect](../scene_lab/motion_vision.py) the two 30 mm red and green tags, fit their planes in inverse depth, and weight pixel centres by observed surface area. Their spacing is 70% of the panel width and their faces sit 12 mm ahead of its centre plane. Estimate rest geometry from the first image only.
2. [Fit](../scene_lab/motion_fit.py) a slide by principal axis or solve for a free pivot from changes in the direction and midpoint of the line joining the markers. Require 10 mm excursion and ≤4 mm RMS residual. Use the slide model up to 0.035 radians of rotation and the hinge model from 0.070 radians. Ambiguous motions count as misses. Reject reversed identities and allow at most one inconsistent moving frame to be dropped from four or more valid pairs.
3. [Identify mass](../scene_lab/motion_predict.py) by minimizing squared marker residuals over 0.35–2.50 kg under a semi-implicit rigid-body model. For slides, project the force onto the estimated rail. For hinges, update the torque about the fitted axis at each tick and include the parallel-axis term in the inertia. Use only the five probe frames.
4. [Author and reopen](../scene_lab/motion_sim.py) each USD panel with a world-anchored revolute or prismatic joint. For batched simulation shift the root and world anchor together. Apply forces through the PhysX tensor interface. The independent response is measured from simulated poses.

| Replay | Probe input | Guide | Mass |
| --- | --- | --- | --- |
| truth | Evaluator | Ground truth | Ground truth |
| static | Rest only | Always world −Y slider | 1.1 kg |
| short | First 100 ms | Fitted | 1.1 kg |
| active | First 200 ms | Fitted | 1.1 kg |
| identified | First 200 ms | Same as active | Inverse model |

An abstention uses the static baseline for replay and scores as an incorrect label. Missing rest geometry falls back to a centred 390 mm panel at zero yaw. Fewer than three valid pairs retain the mass prior. Every fallback contributes to the aggregate.

## Held-out response and scoring

Restart at rest. The new force is (+1.5, −4, 0) N for 30 ticks followed by its opposite for 30 ticks and zero for 12 ticks. None of these frames reach the estimator. All branches see the identical schedule.

The primary metric is mean planar Euclidean distance between corresponding marker centres in the candidate and reference simulations, in millimetres. Average over two tags and 72 post-step poses per panel, then equally across panels. Report the count at or below 5 mm. The planned paired mass effect is active minus identified error, with a percentile 95% interval from 10,000 resamples of whole three-panel groups, seed 11071. It reflects sampling variability within this generator only.

Report three-way guide accuracy including abstentions, mean absolute percentage mass error including priors, axis angle error and pivot location error. The last two are conditional on recovering the right joint family and include denominators. Tag error uses valid XY detections only and reports coverage. [Scorer and verifier](../scene_lab/motion_score.py) re-detect the markers, refit every model and re-score the recorded body poses without Kit.
