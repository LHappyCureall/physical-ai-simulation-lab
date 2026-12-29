# V137 · What happens between contact and lift?

[Target extraction](../phase_lab/contact_data.py) · [Model](../phase_lab/contact_model.py) · [Training](../phase_lab/contact_fit.py) · [Training record](../reference/phase/contact/fit.json) · [Weights](../reference/phase/contact/weights.npz)

On [High 000 in V136](PIVOT_EFFECTS.md), a verified third push had a predicted neighbor displacement of 9.37 mm. The actual trajectory crossed 20 mm during the push and reached 27.16 mm as the paddle lifted. A forecast of where a body settles can miss a brief displacement during contact.

V137 predicts five snapshots of the three bodies and four separate peaks for the **next commanded stroke**. On development layouts it improved early target tracking and reduced peak error on strokes that breached the limit. Across all development strokes its mean peak error increased by 0.25 mm.

## When does drift occur?

The [stroke table](../reference/phase/contact/strokes.npz) contains 4,221 executed actions after the first probe. It draws on V120, V124, V128, V132 and V136 paired, qualification and ablation runs, plus V133 physical branches. Training only sees actions that actually ran. A branch retains the original scene reset and its two recorded prefix observations. Its shifted first endpoint can differ from the nominal forecast inherited from the historical plan.

| First observed displacement over 20 mm in a stroke | Count |
|---|---:|
| At start or during approach | 6 |
| First two thirds of pushing | 3 |
| Final third of pushing | 188 |
| Lift after pushing | 35 |
| Return to park or settling | 0 |
| Stayed within the limit | 3,989 |

These counts describe strokes. A new stroke can begin with drift caused by an earlier stroke. The scorer measures the maximum XY distance from the original **physical reset** of either neighbor at 240 Hz. An abandoned descent and its retreat count as approach until the actual forward push starts. Adjacent phases share their boundary state. The first crossing in the stroke receives one label.

## Separate resets before training

All policies on the same layout, their executed strokes and their V133 continuations stay together. The group key uses the source experiment, panel, family and layout number. The first eight hex digits of SHA-256 over `v137/` plus that key, modulo ten, select buckets 0–5 for fitting, 6–7 for calibration and 8–9 for development. The archive reader enumerates only the historical panels named above.

| Partition | Layouts | Strokes | Branch strokes | Strokes over 20 mm |
|---|---:|---:|---:|---:|
| Fit | 408 | 2,675 | 126 | 161 |
| Calibration | 132 | 824 | 39 | 37 |
| Development | 120 | 722 | 14 | 34 |

Only the fit partition determines input normalization and neural parameters. These historical layouts helped develop the method. A later evaluation on new layouts is required to measure generalization under a changed policy.

## From one command to five positions

For each feasible queue the model reads its first command, addressed body and first nominal pose forecast. It also uses RGB-D pose estimates at reset and decision time, the last measured response and impulse, estimated friction and mass, the goal and the remaining stroke budget. Features include how close a body lies to the projected paddle segment and how much each neighbor has already moved. Simulated ground truth supplies the labels.

The reference trajectory applies 10%, 55% and 100% of the nominal first-step displacement at one third, two thirds and the end of forward motion. It then holds that endpoint through lift and settling. For drift it uses current observed displacement during approach, the larger of current and forecast displacement during pushing and the nominal endpoint displacement for the last two phases.

Four independently initialized networks each have two 48-unit tanh layers. They learn corrections to this reference using smooth L1 losses for 30 XY coordinates and four peak displacements. A separate logit predicts a limit crossing with threefold weight on positive examples. Training uses 40 fixed epochs of Adam and minibatches of 128. At inference the mean residual corrects each reference prediction. The overall drift forecast is the largest of the four phase predictions. The peak head can represent excursions between the five trajectory samples.

## Historical development results

The first two columns are mean target displacement errors. The other columns are errors in predicting maximum neighbor displacement. All values are in millimeters. The displacement comparison uses the physical stroke start as the common origin, so it excludes initial camera position error.

| Method | One third | Push end | Peak MAE | Peak absolute error P95 | Peak MAE on 34 breaches |
|---|---:|---:|---:|---:|---:|
| Nominal reference | 4.01 | 4.12 | 2.35 | 8.60 | 12.94 |
| V137 | 0.81 | 3.76 | 2.60 | 8.46 | 11.89 |

Mean neighbor displacement error at settling rose from 1.63 to 1.81 mm. The remaining 11.89 mm peak error on actual breaches is substantial relative to a 20 mm limit. The forecaster needs separate calibration and physical checks before it can inform action selection.

## Reproduce

In the [analysis environment](../CONTRIBUTING.md) run the following from the repository root. The trainer re-extracts the observed commands and targets, fits the networks, compares the arrays and verifies the recorded input hashes.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p "test_phase_contact.py"
python -B -m phase_lab.contact_fit
```

Use `--publish` in a clean copy without the generated contact files to create the table, model and receipt.
