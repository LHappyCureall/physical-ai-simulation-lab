# V138 · Calibrating the probability of a neighbor breach

[Stroke model](PHASE_CONTACT.md) · [Online prediction](../phase_lab/contact.py) · [Calibration](../phase_lab/contact_risk.py) · [Risk record](../reference/phase/risk/fit.json) · [Weights](../reference/phase/risk/weights.npz)

The event is **either neighbor more than 20 mm from reset at any point in the next stroke**, including approach, pushing, lift and settling. The original weighted classifier overstated the average risk. Calibration improved its Brier score, but a constant base rate still scored slightly better on development data. A high probability threshold alone would miss most breaches.

## Two risk signals

1. V137 supplies the mean logit of four neural networks trained with extra weight on breaches. Its sigmoid gives the uncorrected probability `breach_raw`.
2. A separate regularized logistic model uses 12 geometry and motion features, including requested travel, the nearest neighbor to each projected segment, nominal target motion, current drift and predicted drift. The same 408 fitting layouts supply these coefficients. The L2 coefficient is 20 against the summed binary log loss.

On 132 separate calibration layouts, another logistic fit combines the two scores. Both slopes stay nonnegative. An L2 coefficient of one penalizes their magnitude. All intercepts are unpenalized. The resulting probability is

```text
breach = sigmoid(−0.90838 + 0.09264 × neural_logit + 0.63751 × geometry_logit)
```

All three fits use measured actions. Unexecuted alternatives have no observed breach labels. The [training table](../reference/phase/contact/strokes.npz) groups physical branch replays with their historical starts, including the original V132 runs. Of 39 branch strokes in calibration, one breached the limit. None of the 14 development branch strokes did. Those small subsets cannot validate failure detection on branches by themselves.

## Development check on 120 layouts

There were 34 breaches in 722 executed strokes, a rate of 4.71%. The constant comparator uses the calibration rate of 37/824. Lower is better for Brier score, negative log likelihood and expected calibration error. AUC measures ranking ability.

| Signal | Mean prediction | Brier | Negative log likelihood | Calibration error | AUC |
|---|---:|---:|---:|---:|---:|
| Weighted neural classifier | 6.87% | 0.06975 | 0.28544 | 7.43 pp | 0.598 |
| Geometry alone | 5.95% | 0.04741 | 0.19438 | 3.10 pp | 0.650 |
| Combined and calibrated | 4.44% | 0.04556 | 0.18960 | 2.67 pp | 0.645 |
| Constant calibration rate | 4.49% | 0.04488 | 0.18992 | 0.22 pp | 0.500 |

Expected calibration error weights each bin by its number of strokes. The bins have lower edges at 0%, 1%, 2.5%, 5%, 10%, 20% and 40%. They exclude their upper endpoint except for the last bin.

| Calibrated risk | Strokes | Breaches | Mean forecast | Measured rate |
|---|---:|---:|---:|---:|
| Below 1% | 25 | 0 | 0.86% | 0.00% |
| 1% to 2.5% | 227 | 3 | 1.81% | 1.32% |
| 2.5% to 5% | 280 | 17 | 3.40% | 6.07% |
| 5% to 10% | 123 | 12 | 7.21% | 9.76% |
| 10% to 20% | 61 | 2 | 13.19% | 3.28% |
| 20% to 40% | 6 | 0 | 21.50% | 0.00% |
| 40% or higher | 0 | 0 | — | — |

Only two of 34 breaches received a forecast of at least 10%. The highest bins overpredicted, while the 2.5%–10% bins understated the measured rate. These observations support using a bounded ranking cost alongside geometric and material checks. They give little evidence for a reliable hard stop based on probability alone.

## Reading the output

`contact.predict` returns one forecast per candidate in the supplied order. It records raw and calibrated probabilities, all four phase peaks and their maximum in millimeters. The five frames in `xy_mm` contain target, red and green XY centers in world millimeters, adding predicted displacement to the current observed position. The spread in `spread_mm` is the largest ensemble standard deviation of the push, lift and settle peak predictions. It measures disagreement between the fitted networks and has no coverage guarantee.

## Reproduce

Use the [analysis environment](../CONTRIBUTING.md) with the single-thread settings in [V137](PHASE_CONTACT.md). The command verifies the V137 input hashes, refits both logistic models and checks the calibration receipt and stored model. Use `--publish` only in a fresh destination.

```bash
python -B -m unittest discover -s tests -p "test_phase_contact_risk.py"
python -B -m phase_lab.contact_risk
```
