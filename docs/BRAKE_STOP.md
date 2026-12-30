# V141 · Braking before the neighbor crosses 20 mm

[Controller](../brake_lab/stop.py) · [Historical fit](../brake_lab/stop_fit.py) · [Weights](../reference/brake/stop/weights.npz) · [Data receipt](../reference/brake/stop/fit.json)

In [V140](PHASE_EFFECTS.md), nine of ten violations began in the last third of the push. The initial forecast for every one of those ten strokes was below 20 mm. The arm can observe fresh RGB-D frames while pushing. How far ahead of a crossing can a second forecast warn it?

## A short forecast at each exposure

The observer tracks each neighbor's radial displacement from its registered reset pose. Between two visible observations at most 32 ticks apart, it estimates outward velocity, capped at 1.4 mm per tick. An occluded body retains its own last position. Its velocity contribution expires after 24 ticks. The observer never differences measurements of different bodies.

The regression predicts additional displacement over the next 20 physics ticks (83 ms) from displacement, outward speed, the time left to release, visibility and age. A weighted ridge fit assigns four times the loss to samples whose future peak reaches 16 mm. At inference the larger of the regression and 80% of a short constant-speed extrapolation is added to the measured displacement. This forecast is a heuristic for short-range control. It gives no guarantee on the actual stopping distance.

## Actuation

Once 40% of the forward push has elapsed, a forecast of at least 19.25 mm with observed outward travel of 0.8 mm per eight ticks or a displacement of at least 19 mm triggers a local receding-horizon update. For peak forecast $p$ and previous trim $b$, the controller minimizes the following cost over longitudinal trims $u$ of 0, 3, 6, 8 and 10 mm.

$$
[\max(0,p-0.65u-17)]^2+0.055u^2+0.018(u-b)^2
$$

The assumed 0.65 response is a design choice. The largest request persists through lift. Lateral steering is preserved and the two-dimensional correction stays within 10 mm. The existing ramp limits setpoint changes to 0.85 mm per tick. A very late alert can therefore have little effect. A brake reduces commanded forward travel. It does not instantly stop the arm or a moving body.

## Historical replay

| Panel | Strokes | Crossings | Early alarms on crossings | Alarms on safe strokes | Peak MAE per neighbor |
|---|---:|---:|---:|---:|---:|
| V132 and V136 fit | 593 | 27 | 27 | 55 | 1.59 mm |
| V140 development | 271 | 10 | 8 | 25 | 1.64 mm |

These figures use the full controller in each paired panel, excluding the shared probe and any stroke starting after a breach. Only exposures strictly before the first crossing enter the replay. In development the early warnings gave 1–9 ticks of lead time (4–38 ms). Neither a missed crossing nor a false alarm is removed from the counts. In closed loop a successful intervention can itself keep a stroke below the limit, so the same false-alarm definition cannot be applied after actuation.

Recount from the repository root using the [analysis environment](../CONTRIBUTING.md).

```bash
python -B -m brake_lab.stop_fit
python -B -m unittest discover -s tests -p "test_brake_stop.py"
```
