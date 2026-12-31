# V159 · Learning from extreme turns and visual feedback

[Forecaster](../choice_lab/spin.py) · [Window construction](../choice_lab/spin_windows.py) · [Training](../choice_lab/spin_fit.py) · [Historical scores](../reference/choice/world/fit.json)

A large physical turn and a large prediction error require different tests. We replay sequences containing either one. V159 also learns how to update its angular forecast from the observed effects of completed pushes. In the historical check, one-step error decreased from 6.04° to 5.99°. Four-step error increased from 14.89° to 15.09°. The model remains experimental.

## Which observations reach the planner?

For each completed stroke we project the observed target motion onto the commanded push direction and its perpendicular. With lever arm `b` and observed forward travel `d`, both expressed in tile widths, we use the planar approximation `atan2(b*d, 2 + b*b)` for the expected turn. The innovation is the wrapped difference between the observed change in yaw and this estimate. This approximation is a feature. It does not constrain what the model can predict.

A gated recurrent filter reads 16 features per completed stroke, including the innovation, lateral slip, measured hand impulse and neighbor motion. It reconstructs its state from the available RGB-D history at each decision. The same history conditions every candidate. When the arm completes another stroke the next decision includes that observation. The open-loop forecast uses no further measurements within its horizon.

A second recurrent network starts from that filtered state. It reads 44 features at each planned step. The predicted lever, proximity of a neighbor and weighted spread of the target tiles in the paddle's path are computed from the initial observation and simulated guide. A shared network sees each input and a reflection with signed features negated. The antisymmetric outputs modify yaw. Symmetric outputs estimate reversal, severe error and sign changes across consecutive pushes. The three angular momentum hypotheses, peak values, roll and pitch come from [V155](STEADY_SPIN.md).

## Learning and calibration

Both controller arms and all suffixes of each layout remain in a single partition. The [archive manifest](../reference/choice/world/calibration.json) records hashes and sample counts. A window starts after a probe or later completed push. Only issued commands contribute labels. Shorter windows overlap.

| Source | Layouts with commands | 1 step | 2 steps | 3 steps | 4 steps |
|---|---:|---:|---:|---:|---:|
| Training through V148 | 2,565 | 8,728 | 5,517 | 2,783 | 1,036 |
| V152 validation | 108 | 604 | 388 | 210 | 84 |
| V156 historical check | 108 | 600 | 384 | 207 | 80 |

The 18,064 training endpoints included 1,492 target turns above 30° in magnitude and 346 V155 orientation errors above 30°. Their union covered 1,756 endpoints in 1,516 windows. Every epoch visits those windows twice with weight 0.75 per visit. Other windows have weight one. Horizon weights are 1, 1.1, 1.25 and 1.5. Three 40-unit models train for 32 epochs with AdamW and seeds 159061 through 159063. The loss combines circular endpoint and increment error with event classification.

The ensemble averages signed proposals and reduces the correction as disagreement grows. V152 validation chose a shared gain of 0.25 and a coefficient of 0.625 for moving back toward the physical guide. The guide term is zero on the first step, grows quadratically with horizon and is bounded by 5° after scaling. The selection objective averages horizon means with an additional penalty of 0.25 per degree beyond 30°. A preliminary calibration with independent horizon gains suppressed the entire fourth-step correction on V152. We chose shared gains using V152 and retained the resulting settings for the V156 check.

For reversal logits, validation assigned 37.5% weight to the new estimates. For severe errors and consecutive sign switches it retained V155 logits. All heads have regularized horizon offsets. An additional ridge-logistic fit adjusts the severe-error logit using ensemble spread, proposal size, angular hypothesis spread and the previous interval radius. This last adjustment is capped at one logit unit. Validation refers to V152 throughout.

## Historical check on both V156 arms

These are full SO(3) errors on identical command suffixes. The visual ablation masks just the new recurrent state updates while preserving the V155 context. Lower Brier scores mean smaller squared probability errors. Severe-error labels for each model use its own realized endpoint error.

| Horizon | Windows | V155 | V159 | V159 without new visual update | Severe Brier, V155 → V159 | Reversal Brier, V155 → V159 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 600 | 6.04° | 5.99° | 6.00° | 0.0215 → 0.0212 | 0.1551 → 0.1538 |
| 2 | 384 | 8.73° | 8.84° | 8.83° | 0.0439 → 0.0448 | 0.1721 → 0.1751 |
| 3 | 207 | 13.01° | 13.03° | 13.04° | 0.0946 → 0.1026 | 0.1576 → 0.1688 |
| 4 | 80 | 14.89° | 15.09° | 15.10° | 0.1146 → 0.1103 | 0.0894 → 0.0921 |

Among 91 large first-step turns the mean fell from 10.40° to 10.00°. The four-step count below 10° rose from 42 to 43, while the count above 30° rose from 15 to 16. V159 expected 11.83 severe errors on those 80 sequences. The historical check does not establish reliable long-horizon improvement. It includes both arms of V156. The subsequent V160 evaluation has its own layouts and reports complete post-probe windows from the challenger separately.

## Reproduction

Run the following commands from the repository root in the [analysis environment](../CONTRIBUTING.md) with the contact verifier installed. They validate the historical samples, refit the three models on CPU, compare weights and scores, and check prefix causality and issued-command consistency.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m choice_lab.spin_windows
python -B -m choice_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_choice_spin*.py'
```
