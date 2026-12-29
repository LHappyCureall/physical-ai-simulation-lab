# V138 · Learning returns under a displacement constraint

[Inference](../phase_lab/safe.py) · [Trainer](../phase_lab/safe_fit.py) · [Weights](../reference/phase/safe/weights.npz) · [Training record](../reference/phase/safe/fit.json) · [Next-stroke risk](PHASE_RISK.md)

The controller needs two time scales. The [contact model](PHASE_CONTACT.md) asks how far each body will move during the next stroke. This policy estimates the eventual return and the chance of a neighbor crossing 20 mm over **all remaining actions**. A candidate can have a clean lift and still leave no way to reach the goal safely.

## Data and objective

For each executed command after the first probe we use its registered scene, estimated material parameters, impulse and pose history, command geometry and nominal first-step path. The measured future is used only as supervision. Source layouts are grouped across policies and branch continuations. The [archive](../phase_lab/contact_data.py) covers V120, V124, V128, V132 and V136 plus the 72 V133 continuations. Five decisions occur after a previous breach. Removing these gives 2,670 training, 824 calibration and 722 development decisions. One decision contributes one training example even if its future also appears in an overlapping suffix.

Let $n$ be the number of executed commands from the current decision to the end, $d$ the final target error in mm and $S$ the joint pass indicator. The two Monte Carlo labels are

$$
G = 0.95^{n-1}(S - 0.5\\min(d/50,1)) - 0.02n,
\\qquad C = \\mathbf{1}[\\text{peak neighbor drift}>20\\,\\mathrm{mm}].
$$

Branch labels include drift over the shared prefix. A 40-unit hidden layer with a tanh activation learns a return head by squared loss and a breach head by binary cross-entropy. Both heads estimate consequences under the recorded continuation policies. Values at alternative commands involve extrapolation.

At each historical search we remove infeasible and blocked queues and deduplicate identical first commands. The regularized policy assigns each remaining action weight proportional to $\\exp((Q_G-\\lambda Q_C)/0.35)$. We project 80 dual updates onto [0, 2.5] with step 1.5 using the difference between average expected cost and a 6% soft budget. The three-way V133 interventions train the critics. They stay out of these policy updates because their deliberate endpoint changes were applied after the historical search.

## Three rounds of offline learning

Each round reuses the network, optimizer and dual value from the preceding round. It performs 40 full-batch updates, replaying the earlier examples. The final round adds the V136 records and historical branches. The high-level policy is evaluated in simulation with the resulting weights fixed.

| Added releases | New | Replayed | Menus | Dual | Estimated cost before penalty | After |
|---|---:|---:|---:|---:|---:|---:|
| V120, V124 | 913 | 0 | 913 | 0.447 | 6.38% | 6.37% |
| V128, V132 | 1,183 | 913 | 2,096 | 1.206 | 6.66% | 6.62% |
| V136 and branches | 574 | 2,096 | 2,544 | 1.723 | 6.47% | 6.42% |

The **6% soft constraint remained unmet**. Even choosing each menu's lowest predicted cost gives 5.87% on average. Estimated costs describe the improved distribution over logged menus. At execution the MPC applies the learned preference as a bounded change in commanded cost, $-10(Q_G-\\lambda Q_C)$ mm clipped to [−6, 10] mm. It then selects a feasible queue deterministically. The [next-stroke charge](PHASE_RISK.md) is separate. No return bonus can override a physical veto.

## What was checked before testing?

The original cost head scored 0.09367 Brier loss, worse than a constant training rate of 0.08649 on 120 development layouts. This motivated a second calibration step. For each logit slope from 0 to 1 in increments of 0.01 we fit an intercept that matches the calibration count, then minimize calibration Brier loss. The final slope is 0.31. The 722 development decisions influenced this design choice. They cannot establish an independent gain.

| Development statistic | Constant | Fitted |
|---|---:|---:|
| Return mean squared error | 0.31195 | 0.21865 |
| Breach Brier score after calibration | 0.08649 | 0.08601 |

The calibrated cost head anticipated only 48.10 positive decisions where 69 labels were positive. The retention rule checks both losses against the constants. It is a weak check of predictive quality. The independent physical comparison separately checks actual task passes, drift and latency before deployment.

## Verify

Use the [analysis environment](../CONTRIBUTING.md) with CPU PyTorch and the archived executions. Default commands compare against the release, leaving it intact.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m phase_lab.safe_fit
python -B -m unittest discover -s tests -p 'test_phase_safe.py'
```
