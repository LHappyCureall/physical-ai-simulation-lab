# V148 · Which second push leaves a recoverable finish?

[Measured interventions](BRAKE_BRANCHES.md) · [Training record](../reference/repeat/credit/fit.json) · [Weights](../reference/repeat/credit/weights.npz) · [Planner](../repeat_lab/planner.py)

A shorter push can spare a neighbor yet leave Franka too far from the goal. V148 uses the later **executed** contacts to estimate the value of that trade. Its GPU screen also spends less work on open approaches and stops expanding some unpromising routes.

## What a counterfactual means here

V143 recorded three second pushes on each of 20 restored V140 failure states. The endpoint either stayed fixed or moved back 10 or 20 mm. V140 replanned the remaining strokes using new sensor observations. Each branch includes one to four executed contacts after the probe. Only the first contact was varied experimentally. Later contacts belong to the continuation policy, so there is no experimental comparison of every possible sequence. Simulator contact history can vary after restoration.

[The trainer](../repeat_lab/credit_fit.py) takes 16 complete matched triples for fitting and keeps the last slot (index four) in each scene family out of training. It augments the critic with both controllers from the historical V144 paired panel, grouped by physical layout. There are 67 training and 41 development layouts from that panel. The new V148 physical tests contribute no training data.

| Historical sample | Layouts | Executions | Executions with multiple contacts after probe | Decisions | Target decisions |
|---|---:|---:|---:|---:|---:|
| Training interventions | 16 | 48 | 37 | 140 | 127 |
| Training V144 | 67 | 134 | 115 | 350 | 316 |
| Reserved interventions | 4 | 12 | 12 | 39 | 36 |
| Development V144 | 41 | 82 | 70 | 214 | 197 |

## Multi-step returns

Let $Q_0$ be the [V143](BRAKE_POLICY.md) gain less its multiplier $d$ times the probability of a neighbor violation. The final target error $e$ is in mm. The label $C$ records a violation at any tick of the trajectory, including a later aborted approach. The indicator $S$ requires both a successful finish and no violation.

$$
G_T=S-0.5\min(e/50,1)-0.02-dC,
\quad
G_t=-0.02+0.95\left(0.2 Q_0(s_{t+1},a_{t+1})+0.8G_{t+1}\right).
$$

This is a forward-view SARSA(λ) target with a frozen bootstrap and the logged next action. A penalty can propagate through the entire measured suffix. The critic fits $G_t-Q_0$ with ridge regression on 17 contact features. Predictors use measured geometry, the proposed command, inferred friction and remaining steps. Only target contacts train the residual. Obstacle contacts still affect the return of preceding commands.

The second-push actor learns a softmax over each measured triple. It optimizes 80% average return and 20% average return in the worst quartile of the pooled distribution. Each physical start has equal probability. The gradient is evaluated over all three recorded alternatives with a KL penalty of 0.15 relative to a uniform policy and weight decay of 0.025. Training runs 120 steps of size 0.45.

[Online scoring](../repeat_lab/credit.py) centers critic residuals on the median of the verified target list. It centers actor logits separately on eligible second pushes of at least 30 mm. The update to gain is $0.24\tanh(1.5\,\Delta Q+\Delta\text{logit})$. The actor term vanishes outside those second pushes. The inherited price clips the adjustment to at most 2.4 mm relative to V143. The probability of a violation, descent vetoes and five-material feasibility checks are unchanged. The `norl` control logs the update and pays the original V143 price.

## Historical checks

A pilot that heavily weighted failures raised the mean squared error on V144 development target contacts from 0.2963 to 0.4647. We then calibrated the weight on failure replay and the residual multiplier with five folds grouped by training layout. The selected failure weight was 0.5 per decision and the residual multiplier was 0.2483. Both the pilot and revised estimates are in the training record. The historical development panel informed this redesign.

| Target contacts | V143 mean squared error | V148 critic mean squared error |
|---|---:|---:|
| V144 development | 0.2963 | 0.2908 |
| Reserved V143 branches | 0.6235 | 0.6319 |

These errors compare the uncentered predictions against the same bootstrapped target. The actor and the centered price enter separately in control. When ranking the three executed alternatives by return price alone, the number of passes in the 16 training groups rose from two to three and violations fell from five to three. Both prices retained the original command on all four reserved groups, yielding one success and one breach. The historical comparison gives no evidence of improved control on unseen layouts.

## What changes the GPU budget?

The [scheduler](../repeat_lab/budget.py) switches the batched surrogate from five responses to three only after the second push. It requires estimated friction at most 0.40, observed neighbor drift below 14 mm and a minimum distance to the target-to-goal segment above 55 mm, raised to 58 mm after an angular warning. The narrow CUDA batch keeps the nominal response and both extremes. The high-fidelity solver always checks all five material lanes.

For a third expansion, the planner continues searching if it has no feasible candidate. If it already has one, further expansion requires a feasible two-step handoff with predicted peak displacement at most 17.5 mm and remaining distance below 35 mm. Existing early-stop rules still apply. This can discard a valuable detour. The `nobudget` control restores the V144 screen and expansion rules. A recorded `budget148` lists the device, lane count, number of candidates, number of candidate-response evaluations and whether the new rule ended expansion. The workload depends on observations, so the policy can be replayed without reproducing wall-clock jitter.

## Reproduce

Use the [analysis environment](../CONTRIBUTING.md). The default training command rebuilds the model and compares it with the published coefficients and receipt.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m repeat_lab.credit_fit
python -B -m unittest discover -s tests -p 'test_repeat_credit.py'
python -B -m unittest discover -s tests -p 'test_repeat_budget.py'
```
