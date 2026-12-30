# V146 · Predicting sideways motion from two camera observations

[Servo](../repeat_lab/lateral.py) · [Fit](../repeat_lab/lateral_fit.py) · [Training record](../reference/repeat/lateral/fit.json) · [Coefficients](../reference/repeat/lateral/weights.npz)

How far will the target still move sideways by the time the arm parks? On **628 eligible visual updates** in the V144 recordings, the mean absolute error was **1.66 mm**. Predicting no further lateral motion gave 3.25 mm. Following the original planned endpoint gave 3.16 mm.

## The measurement

The positive transverse axis points left of the planned push in tabletop coordinates. Each example starts at a visible RGB-D exposure. Its label is the signed lateral distance from the observed target center to the measured target center at the end of that stroke, including lift and settling. The controller receives no future pose or physics state.

The [archive reader](../repeat_lab/lateral_data.py) processes all four families, 27 layouts per family, using the full controller only. V132, V136 and V140 supply 324 training layouts. The 108 V144 layouts are held out together. Update counts include repeated observations of the same push, so the rows are correlated.

The model requires two visible target poses at most 32 physics ticks apart. It rejects jumps above 2.5 mm per tick and exposures with fewer than six forward ticks left. We score target pushes after at least 2 mm of advance, with the visible goal distance strictly between 8 and 70 mm.

| Data | Updates | Mean absolute error | P95 absolute error | Static | Planned endpoint |
|---|---:|---:|---:|---:|---:|
| Training | 1,856 | 1.75 mm | 5.31 mm | 3.72 mm | 3.13 mm |
| V144 | 628 | 1.66 mm | 4.69 mm | 3.25 mm | 3.16 mm |

A robust regression uses 16 signed terms from observed slip and advance, the nominal endpoint, remaining travel, estimated friction, contact offset and the previous request. The fitted continuation is clipped to ±20 mm. Subtracting it from the observed lateral goal gap gives the predicted final miss. For the 461 V144 samples where its magnitude exceeded 6 mm, the sign agreed with the final error in all 461. This measures direction under previously executed commands. It gives no estimate of the effect of a new correction.

## From prediction to control

V146 retains [the earlier measured steering response](../pivot_lab/lateral_control.py), estimated from physical interventions on push three. The response is a local approximation. The effect of a late correction can differ from that of changing the endpoint before contact.

For a signed predicted miss above 6 mm in magnitude, the controller subtracts a 4 mm dead band. Let the residual be $e$ and the estimated steering slope be $s$. A regularized least-squares step gives an increment of $es/(0.45+s^2)$. We require $s$ of at least 0.08 and cap the increment at 1.6 mm. The updated transverse request stays within 5 mm and the inherited 10 mm vector limit. If the existing lateral request is already outside that range, it is left alone.

Both neighbors must be visible, with peak measured drift below 12 mm and current forecast below 15 mm. An active V141 brake or a longitudinal request shorter by more than 2 mm suppresses steering. The longitudinal component and the existing servo ramp remain intact. The event log records the predicted signed miss, slope and applied change in `cross_error_mm`, `side_gain` and `lateral_mm`.

## Reproduce

Run from the repository root in the [analysis environment](../CONTRIBUTING.md). The trainer refits the model and checks the saved coefficients, hashes and metrics.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m repeat_lab.lateral_fit
python -B -m unittest discover -s tests -p 'test_repeat_lateral*.py'
```
