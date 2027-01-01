# V172 · When should a repeated gain change the third push?

[Physical assignments](../reference/pulse/branches/audit.json) · [Fit and held-out comparisons](../reference/pulse/returns/fit.json) · [Training](../pulse_lab/returns_fit.py) · [Online controller](../pulse_lab/returns.py) · [Physical fee ablation](../reference/pulse/scores/impact.json)

A third contact can improve target position on one run yet cause a neighbor collision when executed again. In [V165](CARRY_RETURNS.md), an estimated reduction in collision risk outweighed a negative predicted task return on East 021. Both repetitions lost a pass. V172 changes how the controller learns a preference, how it handles uncertainty during a push decision, and what it must demonstrate before promotion.

## What did the historical replays show?

**The original policy and the learner passed the same 20 of 30 held-out executions. The learner did not qualify for deployment.** The learner changed four of 15 held-out contacts. Its mean return improved slightly, but averaging the worse gain from each pair of repetitions gave a negative result. The retained model also left every calibration decision unchanged.

The [branch audit](../reference/pulse/branches/audit.json) covers 68 V168 starting histories, two assignments and two repetitions per assignment, for 272 physical continuations. On High 022, West 022 and East 007, the final approach check replaced the alternative with the original contact on both runs. Excluding those six comparisons left 65 distinct starts and 130 eligible comparisons. The original contacts passed 76 times and the alternatives 68 times. Both sets had seven neighbor violations.

Each assignment had the same pass flag on its two runs in all 130 eligible start–action combinations. Endpoint accuracy still varied. On Low 017, the original command finished [13.01 mm](../reference/pulse/branches/low/full-024.json) and [30.41 mm](../reference/pulse/branches/low/full-062.json) from the goal. Both missed.

### Results by partition

The table compares keeping the original V168 assignment with the contact selected by the V172 learner from the two recorded options. Only the 65 eligible V168 starts appear here. The [independent V172 evaluation](../reference/pulse/scores/paired.json) uses fresh layouts and runs the entire controller.

| Historical partition | Starts switched | Passes, original → selected | Violations, original → selected | Mean gain | Mean of worse gains |
|---|---:|---:|---:|---:|---:|
| Training | 8/43 | 44 → 46 of 86 | 7 → 5 | +0.04117 | +0.03973 |
| Calibration | 0/7 | 12 → 12 of 14 | 0 → 0 | 0 | 0 |
| Holdout | 4/15 | 20 → 20 of 30 | 0 → 0 | +0.00612 | −0.00267 |

Each start counts once in the gain columns. Keeping the original contributes zero. The final column takes the lower of the two realized return changes at each start before averaging. Passes and violations count executions. Of the 43 training starts, 41 involved the target and two involved neighbors. Those two remained unchanged and supplied no actor or critic updates.

The entire training pass gain came from **Low 000**. The original missed at 10.02 and 10.35 mm. The alternative passed at 9.92 and 8.10 mm. Both stayed within the neighbor limit. **Low 018** accounted for the two avoided training violations, but still missed the goal twice.

Among the held-out changes, **Low 016** improved both final errors from about 9.9 mm to about 4 mm. **West 015** and **West 020** lost return on both repetitions while still passing. On **High 014**, the measured changes were +0.124 and −0.023. Both contacts failed both times. The mean gain therefore obscures some downside. The first-execution learner switched five held-out starts and also passed 20/30 with no violations. Its mean gain was +0.00194 and its mean of worse gains was −0.00775. Neither learner recovered a held-out pass.

### Which updates survived?

The [training record](../reference/pulse/returns/fit.json) includes 99 earlier training starts across V161 and V165 in every round. The new V168 target histories brought the cumulative totals to 117, 128 and 140. In the final training set, 48 pairs favored the alternative on both runs, 79 favored the original and 13 yielded a zero actor target.

Checkpoint selection used a **separate 23-start calibration panel** with eight V161, eight V165 and seven V168 starts. The repeated learner retained rounds one, two and three in turn, with margin scales 2.5, 2.5 and 1.0. Each retained candidate kept the original on all 23 starts. The round-three candidate at scale 0.65 switched two starts and avoided two violations. It improved the pooled mean return by 0.02188 but reduced the V161 cohort mean by 0.00397. The cohort check rejected that setting. The first-execution learner rolled back to round one after every round-two setting failed, then accepted round three.

The final repeated checkpoint remains available for research. It failed two independent requirements in the [routing rule](../pulse_lab/routing.py). No retained calibration action changed (`calibration_active=false`, `retention_ok=false`), and the held-out mean of worse gains was below zero. The router therefore keeps V148 as the starting policy in all four scenes. This is a predeployment decision. The historical replays cannot establish how the new controller performs with fresh visual feedback.

## Learn from both executions

Start with an archived V168 physical and sensory history through the second push. Repeat each of two assigned contacts twice, reversing their order on the second execution. Both arms use V168 to finish the trajectory. Each score includes immediate progress, discounted later progress and the terminal outcome, using the [V165 reward](CARRY_RETURNS.md#where-the-reward-comes-from). A pass requires final error at most 10 mm and peak neighbor displacement at most 20 mm throughout the entire run.

For each repetition, subtract the original return from the alternative's return. If those gains are `d0` and `d1`, the actor target is the point in their interval closest to zero.

```text
preference = max(0, min(d0, d1)) + min(0, max(d0, d1))
```

For example, gains of +0.8 and +0.2 give +0.2. Gains of −0.4 and −0.7 give −0.4. Opposite signs yield zero. Each of 64 bootstrap models samples whole layouts. The KL-regularized actor fits these stable preferences. Its critic samples a paired execution and keeps all three return components together. Repeated disagreement reduces the weight of that observation in the critic fit.

The separate `norepeat` learner uses the first realization of every eligible training and calibration pair. Both policies use the same layout partitions, contact features and earlier safety data. Their held-out comparisons include every eligible execution. A missing or vetoed comparison never receives a zero return.

## How much trust should this alternative receive?

V172 estimates a downside margin from the observed half-range of paired gains on similar training starts. The model uses only state and proposal features available before contact. The [contact coordinates](../evidence_lab/returns.py) use estimated friction, goal error, drift and impulse for the state. Six additional coordinates describe the contact. For an alternative, let `d` be its contact-coordinate difference from the current winner. Let `d_i` be the corresponding difference for training layout `i`.

```text
radius_i = abs(d0_i − d1_i) / 2
alignment_i = 2 dot(d, d_i) / max(1e−12, ||d||² + ||d_i||²)
weight_i = exp(−||state − state_i||² / 2) × alignment_i²
repeat_margin = (mean(radius) + sum(weight_i × radius_i)) / (1 + sum(weight_i))
```

Swapping the order of a pair leaves this uncertainty estimate unchanged. One observation at the training mean limits overconfidence when few similar changes have been tried. The margin represents observed variability. Two repetitions cannot establish a statistical guarantee on the next execution. The first-only control has zero repeat margin.

The V162 risk projection sets the price using signed changes in average predicted exposure and a budget of 0.0025. Online, the controller charges only **increases** in predicted exposure. A risk reduction cannot earn a bonus. The full selection rule requires all the following conditions.

- The best remaining proposal and the challenger are unblocked target pushes at decision three.
- State support is at least 0.08. The upper risk estimate is at most 0.20 and the increase in friction-weighted exposure is at most 0.05.
- The actor favors the alternative after the risk charge. At least 65% of the critic ensemble clears both the charge and the repeat margin.
- The critic's mean advantage after the charge exceeds the repeat margin plus the calibrated allowance for ensemble spread.

A qualified candidate can reduce the MPC cost by at most 5 mm. Other costs and the final approach checks can keep the original action. The `norl` comparison restores the V148 return price and retains V172's other modules. It isolates the contribution of the new fee. The V168 and V148 comparison arms test whole controllers separately.

## Continual learning and rollback

Each new source belongs to one partition before filtering. Sort source IDs within each scene and index from zero. Indices 3, 7, 11 and every fourth thereafter form the holdout. Indices 6, 14 and 22, when present, calibrate the policy. Three successive batches introduce the remaining training layouts. Only complete repeated target comparisons can enter training and calibration.

The rehearsal pool includes 53 V161 and 46 V165 training starts, plus eight calibration starts from each generation. Earlier V148, V152 and V157 data contribute to contact supervision. Both policies use the first V157 execution. V161 and V165 holdouts stay outside fitting and checkpoint selection. No V172 qualification, independent test or ablation outcome updates this model.

In each round, four margin scales compete against the retained policy on calibration data. The initial policy keeps the original action. For **each generation separately** the challenger must preserve every prior pass, introduce no new breach, and maintain both mean gain and the mean of the worse repeated gain per layout. A failed round retains the previous weights. The first-only control performs its own selection on first executions.

The training receipt records each scale's calibration outcomes, the latest retained round and the cohort checks. A policy that keeps every calibration action cannot qualify for deployment. If no checkpoint survives, the last candidate remains available for controlled research only. The held-out return and safety checks and the separate scene qualification must still pass before deployment.

## Reading the evidence

The offline diagnostic ranks the two assigned actions directly. It estimates an effect under the archived V168 continuation policy. Online MPC applies the bounded price to a larger candidate set, uses new feedback and may reject an approach. Look at [replayed action changes](../reference/pulse/scores/impact.json) for executed substitutions and at [independent trials](../reference/pulse/scores/paired.json) for overall task performance. Repeated runs share a starting state and must stay grouped for interpretation.

## Verify the saved fit

Use the [analysis environment](../CONTRIBUTING.md) from the repository root. The default commands verify the published archive and rebuild both policies for comparison with the saved parameters. Initial collection uses `--publish` once after the physical branch audit succeeds.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m pulse_lab.interventions
python -B -m pulse_lab.returns_fit
python -B -m unittest discover -s tests -p 'test_pulse_returns.py'
```
