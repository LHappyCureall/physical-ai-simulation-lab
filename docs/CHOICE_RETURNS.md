# V158 · When should a third push change?

[Actor and confidence rule](../choice_lab/returns.py) · [Training](../choice_lab/returns_fit.py) · [Intervention audit](../reference/choice/branches/audit.json) · [Fit and retention checks](../reference/choice/returns/fit.json)

In [V156](STEADY_RESULTS.md), no third-push candidate cleared the return margin. V158 learns which of two physically executed third pushes earned the higher downstream return. It uses repeated runs to estimate how much that preference can change with a new camera stream. The learned update enters the existing MPC cost before the approach.

## What changed in the recorded branches?

**The final actor gained one pass on 16 held-out layouts and failed the calibration retention check in all three rounds.** On the first realization of each held-out layout, it chose six alternative third pushes. The recorded outcomes for those choices yielded 11 passes against 10 for the nominal commands. One neighbor breach occurred under each policy. The actor remains experimental.

The [audit](../reference/choice/branches/audit.json) retained 86 of 87 paired executions across 70 of 71 unique layouts. In High 014 the [alternate trial](../reference/choice/branches/high/full-017.json) executed candidate 2 instead of its assigned candidate 1. Both arms therefore used the same third push. That comparison was excluded before fitting.

| Partition | Eligible layouts | Target layouts | Extra pairs on repeated layouts | All eligible pairs | Switches, unique / all | Passes, nominal → selected | Breaches, nominal → selected | Mean return change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 46 | 44 | 12 | 58 | 16 / 22 | 42 → 42 | 1 → 0 | +0.0317 |
| Calibration | 8 | 7 | 0 | 8 | 1 / 1 | 2 → 2 | 1 → 1 | −0.0079 |
| Holdout | 16 | 15 | 4 | 20 | 6 / 8 | 13 → 14 | 1 → 1 | +0.0442 |

Passes and breaches count all eligible pairs, including the repeats and the four neighbor-directed comparisons where the actor kept the nominal action. The return column averages each layout's realizations before averaging layouts. Repeats provide a measure of variability and do not add independent layouts.

The entire holdout pass gain came from East 021. Its [nominal push](../reference/choice/branches/east/full-030.json) led to a final goal error of 15.21 mm. The [alternative](../reference/choice/branches/east/full-031.json) reduced that error to 5.53 mm while raising peak neighbor displacement from 12.39 to 17.47 mm. This one layout contributed +0.6947 to the sum of layout return changes. Across the other 15 the mean change was only +0.0009. A repeat on Low 007 even reversed the sign of the alternate action's return advantage, from +0.0173 to −0.1104. These comparisons alone cannot establish a gain in live MPC.

### Why the learner stayed experimental

The three rounds trained on 18, 30 and 44 unique target layouts, each with 12 repeated training pairs. On the seven calibration targets, all three candidate multipliers in every round led to the same single switch, Low 011. Both actions failed. The alternative increased final error from 20.04 to 21.71 mm and reduced return by 0.0628. This lowered the mean target-only calibration return by 0.0090. The table includes an eighth, neighbor-directed comparison with zero change, which gives the smaller drop of 0.0079.

No round lost a calibration pass or added a breach. The return decline alone blocked acceptance, so the nominal policy remained the retention reference. The [fit record](../reference/choice/returns/fit.json) records a multiplier of 1.0 in each round because the tie rule selected the central setting. This small panel could not distinguish the three multipliers. The holdout gain did not change that decision.

## Which data can change the policy?

The V157 schedule covers 71 historical V156 layouts in four scenes, with an additional realization on the first four layouts of each scene. The audit requires the same recorded history through push two and checks which command Franka actually issued. Only verified comparisons are scored. An intervention aimed at a neighboring object retains the nominal choice and never trains the target actor.

Within each scene, sort the original layout IDs and number them from zero before excluding unusable comparisons. Positions 3, 7, 11 and 15 form the holdout. Positions 6 and 14 calibrate the confidence multiplier and check retention. The remaining positions supply training pairs. This reserves 16 independent layout identities for the actor holdout, eight for calibration and 47 for training before eligibility and body checks. Every repeat inherits its original partition. These historical starts are separate from the fresh V160 policy evaluation.

The [archived encoder](../repeat_lab/credit_fit.py) and the [online encoder](../phase_lab/safe.py) both use the same pre-contact state, previous motion and impulse history, measured material estimates, command and predicted first-step geometry. Each actor uses 16 features of its candidate, including contact offset, travel relative to the target, estimated neighbor clearance, expected progress and the signed relation between the current and predicted lateral errors. The scene name and layout number are absent from inference. The [tests](../tests/test_choice_returns.py) compare both encoders and perturb held-out outcomes to verify that they cannot affect training or calibration.

## A paired policy gradient

For each arm, the archived return uses the [forward-view λ backup](../repeat_lab/credit_fit.py) with discount 0.95 and λ of 0.8. The terminal reward combines joint success, goal error, a per-push cost and a penalty for exceeding the neighbor limit during the trial. Earlier decisions use the actual V156 continuations and their value estimates.

Let $d$ denote alternate minus nominal features, $g$ the corresponding difference in measured returns, and $p=\sigma(d^\top w/\tau)$ the probability of the alternate action. Each actor maximizes

$$
\sum_i \left[(p_i-1/2)g_i-\tau\,D_{\mathrm{KL}}(\mathrm{Bern}(p_i)\,\Vert\,\mathrm{Bern}(1/2))\right]
-\frac{\rho}{2}\lVert w\rVert_2^2
$$

with $\tau=0.25$ and $\rho=2$. Both outcomes are available, so the exact contribution to the gradient is $p_i(1-p_i)(g_i-d_i^\top w)d_i/\tau$. We start from an equal preference and precondition ascent by the regularized curvature at that point. Backtracking checks the objective for each actor for up to 48 iterations. This is an offline two-action objective. A larger training objective alone cannot establish an improvement in closed-loop success.

Each of 64 actors draws complete layout IDs with replacement. Within each sampled layout, it draws one available pair of executions. This gives a repeated layout the same expected weight as any other. The actors learn from three expanding batches, each covering another third of the ordered positions per scene. Each round refits from scratch with full rehearsal of earlier training layouts. No parameter update occurs during independent testing.

## An adaptive margin

At push three we center each actor's predicted utility over the feasible target commands before applying the contact vetoes. A singleton, a neighbor command or a different push retains the V148 continuation cost. The ensemble gives a mean $m$ and standard deviation $s$ for each centered advantage. The log also records the fraction of members agreeing with the sign of $m$.

* The context vector uses estimated friction, remaining distance, absolute lateral offset, maximum observed neighbor displacement and previous impulse. We scale them by 0.13, 44 mm, 30 mm, 12 mm and 0.20 N·s. Similarity to a training context is $\exp(-\lVert\Delta c\rVert^2/2)$. Let $D$ be the mean of the four highest similarities. If $D<0.08$ the policy abstains.
* Each repeated training layout contributes the absolute change in $g$ across the two realizations divided by $\sqrt{2}$. We average these values by similarity, adding a single observation at the global repeat mean. Call this estimate $R$.
* The threshold is $T=a[(0.32+0.72(1-D))s+0.002+0.05\min(R,0.60)]$. It increases with disagreement, distance and repeat variability. The design is heuristic and offers no statistical coverage guarantee.
* The residual $e=\mathrm{sign}(m)\max(0,|m|-T)$ changes the V148 gain by $0.36\tanh(e/0.075)$ before clipping the total gain to the interval from −1 to 1. The inherited fee can move by at most 3.6 mm per candidate. The update preserves the existing breach probability, penalty multiplier and hard safety checks.

The fixed-margin control uses $1.28s+0.015$. The relaxed control sets the margin to zero and retains the same domain check and gain cap. The no-credit control restores the original V148 continuation fee while retaining all other V160 mechanisms.

## Retention and interpretation

At each round the candidate multipliers are 0.75, 1 and 1.5. On the calibration target layouts we first prefer choices that preserve every previously successful case, introduce no new breach and maintain mean return relative to the latest accepted round. The initial reference always chooses the recorded nominal command. Within each acceptance class we maximize layout-weighted return, breaking ties by closeness to 1 and then by the larger multiplier. Each rejected update leaves the previous reference intact. The final learner remains available for research regardless of its retention flag. Permanent promotion additionally requires independent control evidence.

In the fit file, each row represents one executed pair. Its mean, spread and margin describe the alternate-minus-nominal difference, twice the corresponding centered value for a two-action set. The execution count includes repeat pairs. The mean return gives equal weight to unique layouts. A reported switch means that the stand-alone policy preferred the alternate over the nominal command. Online MPC also prices other actions, geometry, motion and contact risk. A change in return, a changed initial choice, an executed alternative and a physical success are distinct measurements.

## Reproduce

From the repository root, run the following commands in the analysis environment. The default commands verify existing records. Add the publish flag only when producing a fresh set of weights from a verified intervention archive.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_choice_returns*.py'
python -B -m choice_lab.interventions
python -B -m choice_lab.returns_fit
```
