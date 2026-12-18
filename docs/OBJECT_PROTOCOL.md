# V17 and V18 · Evaluation protocol

One checkpoint serves all experiments. Training and validation are separate from the final recordings. Protocol and controller settings are fixed before scoring the held-out splits. We reserve the first four development robot layouts for integration checks. All performance claims concern simulation.

## Splits

[Seeds, controls, and shape indices](../object_lab/protocol.py) determine the inputs. The 71 asymmetric footprints contain 5–7 square tiles. Equivalence includes reflection and quarter turns. This run learns from scratch on 58 shapes, reserves five for development and holds out eight. The test populations share shapes, so comparisons across them do not count as independent replications. Unknown objects come from this same family. Object counts exclude the moving paddle.

| Stream | Train | Development | Held out |
| --- | --- | --- | --- |
| Tumbling, 12 s | 672 each at 2, 3 and 4 bodies | 96 triples and 8 five-body camera checks | 96 triples and 96 five-body worlds |
| Tumbling, 24 s | — | — | 16 eight-body worlds |
| Probe plus a separate paddle action | 9,216 | 288 | 288 |
| Articulated Franka | — | 4 matched layouts | 12 matched layouts × 4 policies |

World dynamics run at 120 Hz. Every 100 ms the model predicts position, orientation, directed contact logits and planar RMS error. Training windows mix 12-second sequences with random restarts. All 36,000 updates use both tasks. Minimize the validation sum of mean XYZ mm, 0.6 × mean rotation degrees, 4 × target endpoint mm, 100 × summed free-body property MAEs and 60 × summed paddle property MAEs in kg and coefficient units. Fit one scalar RMS gain per stream on the same validation sets. Score the selected weights without test fitting.

## Information boundary

- Sample object mass from 0.12–0.33 kg independently of geometry. Sample coefficients on interleaved grids in [0.08, 0.56). Table coefficient is 0.32. Score the assigned object coefficient, which differs from the effective contact coefficient.
- In free motion a separated one-second pulse trial shares shapes and properties with the query. Its known impulse and seven simulator-measured X displacements supply the identification input. The forecast receives initial rigid state, geometry, probe code and prescribed external impulses. It never reads future contact or motion labels. In the vision subset, the scan supplies geometry, and subsequent corrections use RGB-D bursts.
- For paddle training, measure the first stroke's displacement, yaw change and aggregate hand impulse. Predict a stroke under a different starting yaw. Only the target has a probe code. The response predictor learns from training labels and evaluates hypothetical properties at planning time.
- For Franka, use the canonical RGB-D scan, observed poses, previous commands and summed hand impulse per stroke. Reobserve after each push. Initial target mass varies by layout. Target friction is fixed within split at 0.172 for development and 0.427 for test. Do not claim friction generalization from robot trials alone. All four policies receive the same three-stroke budget, including the probe. Use the first response for identification and the most recent RGB-D pose for replanning.

## Comparisons

1. Compare full prediction against pose hold, a zero probe code, codes shifted across worlds and disabled graph messages. Keep checkpoint and controls fixed. These are inference interventions. Use an unordered pair label when summed normal impulse exceeds 0.001 N s within a 100 ms block. Report average precision and prevalence.
2. Score mean and final centroid distance, SO(3) geodesic angle and one-second impact windows. A new scene impact needs 12 clear ticks after prior contact. A window begins at the 100 ms block containing a tick over 0.001 N s. Include only complete windows. Score raw predictions with no table projection. Report observed XY RMS alongside predicted RMS and empirical coverage.
3. Use the first eight five-body test worlds for RGB-D. Compare open forecasts, latest pose hold, measured resets at 1 and 5 Hz, and a two-frame angular-velocity prior. Measurements affect only later predictions. Missing updates extend the old forecast.
4. Blind and fixed execute the same centered stroke. Blind ignores its response for identification. Active and risk choose a probe by trading progress against dispersion of predicted measurements across nine hypothetical property pairs. Risk adds a penalty of 0.85 × predicted XY RMS during subsequent planning. Score final goal distance, fraction within 10 mm, changes over 5 mm, matched bootstrap intervals, prediction calibration and property errors. Retain all trials, including perception failures and early stops.
