# V147 · How far will a neighbor keep sliding?

[Guard](../repeat_lab/early.py) · [Fit](../repeat_lab/early_fit.py) · [Training record](../reference/repeat/early/fit.json) · [Weights](../reference/repeat/early/weights.npz)

The [V141 guard](BRAKE_STOP.md) sometimes warned only a few physics ticks before a neighbor crossed 20 mm. V147 estimates how much more a neighbor may move after a negative longitudinal request. On archived V144 observations, adding this warning identified **eight of eight** crossings in advance, up from seven. It also warned on **39** strokes without a crossing, up from 25.

## What the model learns

Each training row represents one neighbor at one exposure with the inherited longitudinal request more than 0.5 mm shorter than nominal. The label is the largest remaining growth in radial displacement from the physical reset center, measured from that tick through lift, parking and settling. We stop sampling a stroke at its first crossing and exclude strokes that had already violated the limit. A negative position request is a proxy for braking. The measured response includes servo lag, contact and subsequent controller actions.

The [reader](../repeat_lab/lateral_data.py) uses the same 324 training and 108 held-out historical layouts as [V146](REPEAT_LATERAL.md). The fitted upper expectile penalizes underestimates three times as strongly as overestimates. The 11 terms use visible displacement, positive radial speed, observation age, estimated friction, stroke geometry and time remaining. Coefficients never receive the physical trajectory, current brake decision or future observations at inference.

| V144 sample set | Neighbor updates | Runout MAE | Predict zero MAE | Underestimated by over 2 mm |
|---|---:|---:|---:|---:|
| All negative requests | 646 | 0.72 mm | 0.59 mm | 8 |
| Outward speed ≥ 0.8 mm per eight ticks | 111 | 1.59 mm | 2.85 mm | 6 |

The guard improves mean error among moving neighbors and overpredicts many nearly stationary examples. Negative requests can persist for several exposures, so these counts include correlated observations.

## When Franka slows down

Every exposure updates the [independent velocity tracks](../brake_lab/stop.py) for both neighbors. For each body the guard adds its learned runout, one extra eight-tick reserve at the current outward speed and motion estimated during occlusion to its last measured drift. The reserve is a design margin of 33 ms at 240 Hz. It does not measure hardware latency.

A body must meet both the outward speed threshold above and a projected peak of at least 19.25 mm. More than five forward ticks must remain. The controller asks for a 2–5 mm reduction in forward travel and retains the strongest such limit through lift. An inherited stronger brake always wins. The [V146 steering component](REPEAT_LATERAL.md) is preserved, and the arm still rate-limits the combined request.

The log separates the V141 alarm and trim (`base_alarm`, `base_trim_mm`) from the V147 warning and additional trim (`early_alarm`, `early_trim_mm`). The triggered body's forecast includes `runout_mm` and `early_peak_mm`. A warning with a zero incremental trim can occur when the inherited servo already requested enough reduction.

## Reading the replay

On 287 recorded V144 strokes, first warnings preceded crossings on seven strokes by a median 13 ticks with V141. The combined detector warned on eight by a median 12.5 ticks. The medians use different sets. On the same seven, the first warning moved earlier in four cases and was unchanged in three. Earlier intervention may help or cause undertravel. Fixed observations cannot establish either effect.

## Reproduce

Run in the [analysis environment](../CONTRIBUTING.md). These commands recompute the model and check the published receipt without replacing it.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m repeat_lab.early_fit
python -B -m unittest discover -s tests -p 'test_repeat_early*.py'
```
