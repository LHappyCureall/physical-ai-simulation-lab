# V90 · When does spin reverse after impact?

[Forecast](../relay_lab/world.py) · [Training](../relay_lab/fit.py) · [Physical labels](../relay_lab/windows.py) · [Independent audit](../relay_lab/momentum.py) · [Tests](../tests/test_relay_spin.py)

A reversal can happen early in a collision and disappear by the end of the push. V90 predicts the sign of target spin at three times after the peak. A second check asks whether the signed momentum trajectory produced by the model actually changes direction. Comparing the two exposes false alarms even when a classifier catches a rare event.

## From a scanned shape to three samples

The [frozen V86 model](RECOVERY_WORLD.md) supplies nominal rotation, peak angular momentum and post-peak impulses. V90 projects the scanned target tiles into the approaching paddle's frame at each predicted starting pose. The [contact patch](../stage_lab/contact.py) gives soft weights to tiles near the incoming face. Weighted lateral position, leverage and spread add information about asymmetric contact. A GRU with 24 hidden channels processes 33 features per stroke across the command sequence. It sees each signed input alongside its reflected counterpart. Taking their half-difference gives signed corrections. Their half-sum supplies event scores and projection weights.

For each push we use the tick of maximum angular speed as the reference. At 240 Hz, offsets of 6, 12 and 24 ticks correspond to 25, 50 and 100 ms. Samples that would fall outside a stroke use its last in-stroke tick. A reversal requires opposite signs of vertical angular momentum at peak and sample, with both magnitudes strictly above $5\times10^{-5}$ kg·m²/s. The classifier uses a class-balanced objective. Its scores rank events and do not estimate calibrated frequencies.

We learn separate attenuation factors for the previous model's three interval impulses. At each sample, a gate shifts the predicted target momentum toward the opposite sign. Differences between successive shifts give additional impulse exchanges. Each exchange adds the same magnitude with opposite signs to the target and the rest of the system, leaving net external impulse unchanged. A distinct weighted projection for each interval then enforces

$$
\Delta L_{\mathrm{target}}+\Delta L_{\mathrm{rest}}-J_{\mathrm{external}}=0.
$$

The fixed origin is the target center at peak spin. The rest includes neighbor spin and all orbital terms. The external label is reconstructed from total momentum change. It can include the paddle, floor and numerical error. A trapezoidal integral of target momentum divided by estimated inertia contributes to the orientation correction. The head updates the settled yaw while retaining the earlier translation forecast. We compute the angular error against full three-dimensional orientation.

The [V92 planner](../relay_lab/planner.py) uses orientation when scoring alternative verified commands. For a given branch, the input includes the starting RGB-D observation, previous stroke impulse, material estimates, scanned target and nominal guide. Forecast inputs exclude later images and measured contact states. The open-loop audit replays the issued commands. The arm itself can update its plan after observing the next state.

## Training and historical checks

The [window index](../reference/relay/world/windows.json) records source digests. V90 uses the historical V86 fit partition through V84. The earlier held-out partition now serves as calibration. The [V88 study](RECOVERY_RESULTS.md) was visible when designing this experiment, so we reserve independent evaluation for V92.

| Partition | Layouts with a post-probe action | One step | Two | Three | Four |
|---|---:|---:|---:|---:|---:|
| Fit through V84 | 695 | 1,974 | 1,279 | 677 | 253 |
| Calibration through V84 | 153 | 426 | 273 | 146 | 58 |
| V88 historical check | 105 | 310 | 205 | 115 | 50 |

The objective balances the four horizons. Terms cover orientation, peak spin, transient momentum, impulse increments and three reversal labels. Windows with contact on at least two distinct pushes receive an extra 20% weight starting at the second such push. The [fit log](../reference/relay/world/fit.json) records the 60 calibration settings and selected checkpoint. Training used seed 90041, 100 full-batch AdamW updates, correction gain 0.5 and logit threshold zero. Three additional fits remove the event loss and gates, the interval projections or the new GRU's cross-push memory. The embedded V86 weights remain frozen in every fit.

| V88 historical check | One-step mean | Four-step mean | Four-step P95 | Transient MAE at step four | 100 ms hits / false alarms |
|---|---:|---:|---:|---:|---:|
| V86 | 5.567° | 10.168° | 29.045° | 0.138 | 1 / 3 |
| V90 | 5.551° | 10.266° | 30.292° | 0.190 | 1 / 12 |
| Without event learning | 5.568° | 10.180° | 29.351° | 0.148 | 0 / 3 |
| Without projection | 5.579° | 10.339° | 30.442° | 0.187 | 2 / 16 |
| Reset memory each push | 5.660° | 10.163° | 28.538° | 0.160 | 1 / 4 |

Transient MAE averages the three signed momentum errors in units of $10^{-3}$ kg·m²/s. The [historical audit](../reference/relay/world/hold.json) shows why physical balance alone is insufficient. At step four, projection reduced the mean absolute balance defect from 0.124 to below $10^{-16}$, but all three impulse channels had higher errors than predicting zero. V90 increased mean orientation error by 0.098° with a paired 95% interval from −0.91° to +1.11°.

All four observed fourth-step reversals first appeared at 100 ms. The classifier caught three and raised 19 false alarms at that time. The momentum trajectory caught one, with 12 false alarms, and never identified the correct first sample among those four reversals. The timing matrix in the audit uses rows for measured events, columns for predicted events and the same order on both axes, starting with no reversal, then 25, 50 and 100 ms.

## Independent V92 executions

The [motion audit](../reference/relay/momentum.json) rebuilds 277 post-probe windows from 108 independently initialized layouts. It uses only the commands actually issued by the full V92 controller. A four-step window requires all five pushes, including the probe. Early stops therefore change which layouts contribute at longer horizons. Twenty of the 29 four-step windows come from the two rotated lanes.

| Forecast step | Windows | Layouts | V86 mean | V90 mean | V86 − V90, paired 95% interval | V86 / V90 transient MAE |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 277 | 108 | 6.377° | 6.314° | −0.013° to +0.140° | 0.184 / 0.185 |
| 2 | 169 | 88 | 9.702° | 9.794° | −0.326° to +0.127° | 0.173 / 0.187 |
| 3 | 81 | 52 | 13.329° | 13.630° | −0.821° to +0.217° | 0.171 / 0.186 |
| 4 | 29 | 29 | 16.908° | 16.099° | −0.617° to +2.151° | 0.165 / 0.178 |

The four-step mean fell by 0.809° from V86. The paired interval includes zero. The [separate rollout audit](../reference/relay/rollout.json) reports 16.389° for the guide before either rotation head. V90’s median was 7.531° but its P95 reached 61.427°. Only 18 of the 29 windows were below 10°. The mean therefore missed the 10° target. Of the 29 windows, 28 included contact on at least two pushes. Their means were 16.903° for V86 and 16.226° for V90.

Projected impulse balance held to within $2\times10^{-16}$ in the reporting units at step four. The underlying impulse errors remained substantial. For target, rest and external increments respectively, the mean absolute errors were 0.191, 0.201 and 0.204. A zero-increment forecast scored 0.146, 0.135 and 0.201. The exact balance equation still allows the individual impulses to be wrong.

### Which reversals survive for 100 ms?

![Measured spin reversal on East 000 and false alarm at 100 ms on High 002, with reversal counts from 29 four-step windows](../reference/relay/reversal.png)

The [figure generator](../relay_lab/reversal.py) chooses one measured reversal and one V90 physical false alarm at 100 ms. Each selection prefers the longest horizon, then multiple contact-bearing pushes, then the lowest case number, family order and earliest start. Both examples forecast the fifth push from the observation before push two. The curves show signed vertical angular momentum in $10^{-3}$ kg·m²/s.

- **[East 000](../reference/relay/paired/east/full-000.json)** reversed from −0.925 at peak to +0.207 at 25 ms and remained at +0.133 at 100 ms. V90 got the peak sign wrong. It predicted −0.033 at 100 ms, inside the threshold band, so it missed the lasting reversal. V86 predicted +0.079 after a negative peak. The [camera film](../reference/relay/east-pair.mp4) also shows the fallback on the preceding push.
- **[High 002](../reference/relay/paired/high/full-002.json)** reversed briefly at 50 ms, when measured momentum reached −0.061. It was back at +0.010 by 100 ms. V90 predicted −0.088 and −0.063 at those times. It detected the brief reversal but reported it for too long.

| Sample | Measured reversals | V86 hits / false alarms | V90 hits / false alarms | V90 classifier hits / false alarms |
|---|---:|---:|---:|---:|
| 25 ms | 2 | 0 / 1 | 1 / 6 | 2 / 17 |
| 50 ms | 6 | 0 / 2 | 2 / 3 | 5 / 19 |
| 100 ms | 5 | 2 / 4 | 1 / 3 | 3 / 15 |

Eight fourth-step pushes reversed at least once in the three samples. V90 predicted the correct first reversal time for two of those eight. V86 got none. At 100 ms V90’s physical forecast caught only one of five reversals. The classifier caught three, but 15 of its 18 alerts were false. A useful next test would separate brief reversals from sustained ones and evaluate thresholds on held-out calibration layouts before allowing an alert to change a contact plan.

## Reproduction

Run these modules from the repository root with the native verifier and CPU PyTorch. The first three checks rebuild the window arrays, refit all variants and verify the historical results against disk. For a fresh run in an empty archive, append `--publish` once to each of those commands. The resulting [weights](../reference/relay/world/weights.npz) embed the exact reference model.

```sh
python -m relay_lab.windows
python -m relay_lab.fit
python -m relay_lab.momentum --historical
python -m unittest discover -s tests -p "test_relay_spin.py"
```

After the V92 physics and open-loop audits, run `python -m relay_lab.momentum` to verify the independent test. Use `--publish` once to generate the report in a fresh checkout. The audit reconstructs labels from measured states, checks the complete list of commands and contact onsets, and compares both models against the rollout file. Its paired difference intervals resample entire layouts 2,000 times to keep overlapping windows together.

The motion intervals above use this 2,000-draw bootstrap. The rollout report separately uses 5,000 draws for its comparisons. To reproduce the figure, install Matplotlib and write a new PNG with `python -m relay_lab.reversal --out runs/reversal-review.png` in an existing output directory. The generator checks the rollout digest and all three cohort counts against the motion audit.
