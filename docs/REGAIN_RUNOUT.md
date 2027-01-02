# V173 · How far will the target still be from the goal after braking?

[Estimator](../regain_lab/runout.py) · [Fit and replay](../regain_lab/runout_fit.py) · [Historical results](../reference/regain/runout/fit.json) · [V169 physical interventions](PULSE_STOP.md)

In V169 East 008, capping Franka's forward motion kept the neighbor within 20 mm of its starting point. The target stopped 21.46 mm from the goal. V173 predicts this remaining gap and gives the next planning step a direction and distance to consider for a follow-up push.

## What the arm can know

A new estimator starts on each stroke. Until the brake latches it tracks target velocity in the filtered RGB-D stream. A missing target can use the [V167 tracker](CARRY_VISION.md) for position. Only observations update velocity. Gaps longer than 32 physics ticks reset the estimate. One tick is 1/240 second.

The estimator projects motion onto the stroke's forward and left axes and predicts the target's remaining travel before settling. A sliding prior uses a nominal friction coefficient of 0.35. A nine-coefficient regression adds a displacement from the observed velocity, elapsed time, remaining push time, planned endpoint and visual correction. Each feature transforms with the stroke direction. The total forecast is limited to 52 mm. The prediction subtracts this travel from the current goal offset.

The output `runout173` is null before the brake. After braking it records the expected goal offset in world XY and stroke coordinates. The confidence score is `1 / (1 + uncertainty_mm / 6)` on supported frames and zero elsewhere. Uncertainty includes a per-phase empirical error scale, observation age and visual noise. This score is a ranking heuristic with only five calibration strokes.

At least two sightings are required. An observation older than 16 ticks suspends the request. A measured height change over 4 mm from the start disables requests for the rest of that stroke. With confidence at least 0.45, the estimator requests a follow-up only when the predicted gap exceeds 10 mm plus the error scale. The suggested object travel is the gap less 5 mm and half the error scale, capped at 32 mm. The planner still needs a fresh observation, remaining budget, a feasible approach and clearance for neighboring objects. Only issued commands count as executed recoveries.

## Training and retrospective check

* The 16 V169 speed-limited replays provide one common camera observation each at the intervention tick. After that point the recorded V168 images belong to the original trajectory. They never enter the corresponding intervention's features. The label comes from the limited PhysX run after lift, park and settling.
* Another 265 ordinary V168 target strokes provide examples from the last 16 ticks of commanded travel through lift. Each ordinary stroke receives 5% of the weight of a limited stroke, divided among its usable frames. A Huber-weighted ridge fit uses 1,611 supported frames in total.
* Five full-controller stops in the V172 gate and ablation panels provide the 75th percentile of position error at onset, while moving or occluded, and while nearly still. The resulting scales are 6.74, 2.09 and 0.75 mm. The minimum scale is 0.75 mm.
* The V172 paired panel provides 17 additional stops. The height veto reflects a review of an exceptional event in this panel, so these retrospective figures are descriptive. A new V176 paired panel tests the frozen model.

Mean errors below use one exposure per brake and include all 17 stops. The vector error measures XY separation from the settled target. The scalar error measures the absolute difference in distance to goal.

| Observation | Model | XY error (mm) | Distance error (mm) |
|---|---|---:|---:|
| First brake | Hold observed position | 24.26 | 19.45 |
| First brake | Sliding prior | 18.21 | 14.99 |
| First brake | Learned | 17.34 | 14.70 |
| Last exposure | Hold observed position | 13.23 | 11.76 |
| Last exposure | Learned | 13.22 | 11.78 |

At brake onset the learned estimate reduced mean XY error by 0.87 mm relative to sliding alone. By the last exposure most objects had already stopped. On 16 supported final observations, holding position gave 0.069 mm mean error and the learned model gave 0.070 mm. The learned model offered no measurable late advantage here.

In East 007 the target rose during lift. At the final exposure the planar model predicted a gap of 41.80 mm. The actual gap was 241.35 mm. The height veto withheld the request. This case remains in the all-stop metrics. The final exposures produced 12 requests, all outside 10 mm. One occurred on push five, after the available action budget had been used.

### Would the planner have a follow-up action?

The [contact generator](../regain_lab/topup.py) blends the estimate with the next settled observation. It rejects a direction cosine below 0.8, neighbor motion of at least 19 mm or a height change over 4 mm. The paddle approaches the scanned rear surface, then travels a friction-adjusted distance. Travel to first contact is separate from the predicted object displacement.

In the [historical replay](../reference/regain/runout/proposals.json), eight of the twelve requests survived reobservation and had a geometrically feasible target-first stroke. This counts possible proposals. V176 checks the material response, moving bodies and descent before issuing any command.

## Reproduce on CPU

Run from the repository root. These commands rerun the tests, fit and geometric replay against the frozen weights and source hashes.

```powershell
python -B -m unittest discover -s tests -p test_regain_runout.py
python -B -m regain_lab.runout_fit
python -B -m regain_lab.topup_replay
```

After collecting and scoring all 108 fresh paired layouts, use the following commands to write and then verify the new audit. For an existing audit use the second command only.

```powershell
python -B -m regain_lab.runout_fit reference/regain --audit --publish
python -B -m regain_lab.runout_fit reference/regain --audit
```
