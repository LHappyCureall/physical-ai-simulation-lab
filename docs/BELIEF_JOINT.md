# V151 · How much farther should the paddle move?

[Feedback controller](../belief_lab/joint.py) · [Training](../belief_lab/joint_fit.py) · [Fit record](../reference/belief/joint/fit.json) · [Weights](../reference/belief/joint/weights.npz) · [Recorded-input replay](../belief_lab/joint_replay.py)

When a target is short of its goal and drifting sideways, an extra push can amplify the sideways error. V151 estimates how far the target will still move along each axis of the push. It then evaluates changes in paddle travel and steering together. All positions in the optimizer are in millimeters. The two axes point forward and left relative to the command.

## What the arm can observe

Two target observations at most 32 physics ticks apart give an estimate of progress and slip. The model also uses the nominal endpoint, offset from the contact line, commanded speed profile, time remaining, previous steering request, estimated mass and estimated friction. Only training labels read the settled simulator position. The label is the target displacement from the current observed center to the measured center at the end of that stroke, including lift and settling.

The fore-aft component uses 25 features. The transverse component extends the [V146 features](REPEAT_LATERAL.md) to 22. A shared robust weight downweights samples whose Euclidean error exceeds 4 mm. We refit the two regularized regressions ten times. The conditions for an eligible target update include a visible target, at least 2 mm of advance, a goal distance strictly between 8 and 70 mm, no apparent jumps above 2.5 mm per tick, and at least six forward ticks left.

## Prediction on held-out recordings

The [reader](../repeat_lab/lateral_data.py) supplies 432 training layouts from V132, V136, V140 and V144. A separate 108 layouts from V148 are held out. Multiple updates from one push are correlated. Errors describe remaining travel under the recorded controller.

| Data | Eligible updates | Forward MAE | Left MAE | Mean vector error | Planned endpoint error | Vector error P95 |
|---|---:|---:|---:|---:|---:|---:|
| Training | 2,484 | 2.26 mm | 1.68 mm | 3.12 mm | 5.08 mm | 8.12 mm |
| V148 | 596 | 2.34 mm | 1.70 mm | 3.21 mm | 5.48 mm | 8.10 mm |

A predicted forward shortfall above 10 mm flagged 298 of the 596 updates. The actual shortfall at the end of the stroke exceeded 10 mm in 303 updates. The two sets shared 273 updates. Some intermediate strokes deliberately end short of the final goal.

## Coupled control and braking priority

The local response matrix estimates changes in the settled target center per millimeter of endpoint change. Each column is a componentwise median of measured finite differences in the original command frame.

* The forward column uses 16 [V143 triples](../reference/brake/branches/audit.json). We subtract target positions after the second stroke for the 20 mm shorter and original variants, then divide the original minus shortened difference by 20 mm.
* The left column uses 20 [V133 triples](../reference/pivot/branches/audit.json), comparing the two opposite 4 mm offsets after the third stroke.

The resulting columns are approximately (0.955, −0.040) and (0.100, 0.149). The last indexed case of each family stays outside each fit. Only eligible target contacts count. Across three reserved forward pairs and four reserved steering pairs the mean absolute errors in the principal response were 0.075 and 0.182 mm/mm respectively. Steering sensitivity is particularly uncertain. These measurements vary full commands on older reconstructed states. Their use for late corrections is a local approximation.

For a predicted endpoint error vector $e$, proposed offset change $u$, response $J$ and $r$ forward ticks remaining, V151 minimizes

$$
\left\|e - \min(0.85,r/20)Ju\right\|_2^2 + 0.55u_{\rm fwd}^2 + 0.85u_{\rm left}^2.
$$

The 25 candidates combine forward increments from 0 to 4 mm in 1 mm steps with lateral changes from −1.5 to +1.5 mm in 0.75 mm steps. The controller requires more than 7 mm of predicted total error, more than 4 mm of shortfall for positive thrust, and more than 5 mm of signed lateral error for steering in the corrective direction. It retains the inherited request if the predicted distance reduction is at most 0.05 mm. The final added command fits within a 5 mm limit per axis and the existing 10 mm vector limit. An inherited offset outside those bounds can always be retained.

The optimizer runs only during forward motion with 6–34 ticks left, speed at least 0.05 mm per tick, and a nominal endpoint within 25 mm of the goal. Both neighbors must be visible, their observed peak below 12 mm, and both drift predictions below 15 mm. A [V141](BRAKE_STOP.md) or [V147](REPEAT_EARLY.md) warning, latched brake or negative inherited request inhibits further joint intervention for that stroke. The downstream rate limiter still smooths the request.

## What would the requests change?

A [fixed-input replay](../belief_lab/joint_replay.py) uses all 2,765 logged V148 updates across 289 post-probe strokes. Holding poses and the previous request fixed, V151 changes 108 requests on 64 strokes. There are 91 forward changes, 62 lateral changes and 45 with both components. The replay cannot determine the resulting physical success rate. A physical comparison needs the new commands to be executed.

Events expose `predicted_gap_mm` and `predicted_side_mm` when a prediction is available. The signed increments are `joint_forward_mm` and `joint_left_mm`. The local surrogate estimates the reduction in distance in `joint_gain_mm`. The flag `joint_active` records an intervention.

## Reproduce

Use the [analysis environment](../CONTRIBUTING.md) and the published historical traces.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m belief_lab.joint_fit
python -B -m belief_lab.joint_replay
python -B -m unittest discover -s tests -p 'test_belief_joint*.py'
```
