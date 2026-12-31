# V162 · Can Franka repeat a better third push?

[Intervention audit](../reference/evidence/branches/audit.json) · [Offline learner](../evidence_lab/returns_fit.py) · [Online pricing](../evidence_lab/returns.py) · [Round decisions and scores](../reference/evidence/returns/fit.json)

In V160, a change of third push on High 023 produced a repeatable failure. V162 asks how much return changes when Franka takes a different action from the same observed and physical state, and how often that action pushes a neighbor past 20 mm.

## What did the retained policy change?

**The learner switched actions on five held-out layouts. All ten repeated comparisons kept the original pass or fail outcome.** Both policies passed 30 of 38 held-out executions. Mean return increased by 0.00045 across 19 layouts. These matched branches show no gain in held-out joint success.

The audit retained 164 of 166 paired executions. Both comparisons on West 026 were ineligible. Each remaining layout contributed two comparisons, one for each repeat.

| Partition | Layouts | Target layouts | Layouts switched | Passes, original → selected | Breaches, original → selected | Mean return change |
|---|---:|---:|---:|---:|---:|---:|
| Training pool | 54 | 53 | 7 | 81 → 81 of 108 | 6 → 8 | −0.03720 |
| Calibration | 9 | 8 | 2 | 14 → 16 of 18 | 0 → 0 | +0.06454 |
| Holdout | 19 | 18 | 5 | 30 → 30 of 38 | 0 → 0 | +0.00045 |

The table includes one neighbor-directed layout per partition, where the learner always kept the original command. Passes and breaches count executions. The training pool includes all available rounds, even the final batch that failed retention.

### Why round two survived

The three rounds used 20, 36 and 53 target layouts. Rounds one and two both preserved a repeated recovery on **West 015**. The original commands missed the goal by 13.07 and 12.73 mm. The alternatives finished at 9.23 and 7.48 mm, inside the 10 mm limit. This one layout accounts for both extra calibration passes. Every margin tested in round three lost both passes. The learner rolled back to round two with a margin multiplier of 1.0.

The retained policy's projected increase in mean training exposure was 0.00023, within the 0.0025 budget. Weighting *observed* breach differences by its stochastic action probabilities instead gave an expected increase of 0.99 percentage points. The two extra breaches in the table come from deterministic choices over the larger training pool. The model's exposure constraint alone could not ensure safe physical execution.

### How the policy handled High 023 and High 022

* **High 023** retained the [original command](../reference/evidence/branches/high/full-036.json) on both repeats. Both passed, with neighbor peaks of 12.07 and 11.22 mm. The [alternative](../reference/evidence/branches/high/full-037.json) displaced a neighbor by 32.80 and 32.48 mm. The estimated risks were 9.2% and 16.8% respectively. The alternative lost eligibility for a positive bonus.
* **High 022** exposes the opposite error. Both choices missed the goal. The original kept peak drift below 10 mm, while the [selected alternative](../reference/evidence/branches/high/full-035.json) reached 27.89 mm twice. The classifier assigned both actions about 4.3% breach probability.

Both cases first entered the training memory in rejected round three. The retained model saw neither pair during fitting. Their outcomes help diagnose the model, and the formal holdout remains separate.

The risk model predicted 6.02 breaches in aggregate over 72 held-out target actions. Zero occurred, including on all 20 actions with estimated friction at or above 0.355. The corresponding Brier scores were 0.00910 overall and 0.00889 in that high-friction subset. With no positive events, this sample cannot measure how often the classifier detects an actual breach.

## What counts as evidence?

V161 schedules 83 historical V160 starts across four scene families. For each start, Franka executes the proposed and alternate commands twice in opposite orders, for 332 planned continuations. The [audit](../evidence_lab/interventions.py) checks the prefix through push two, both assigned commands and the actual contact actions. A changed or unexecuted command disqualifies that comparison.

A repeat supplies information about execution variability. Each layout has one vote in the mean return change. The fit record also reports the number of target layouts on which the learned choice converted **both** failures into passes, or **both** passes into failures. A return sign flip means that the two runs favored different actions. These counts isolate unstable effects that can disappear in an average.

Within each family, number the sorted source IDs from zero before checking execution. Every fourth start beginning at position 3 goes to holdout. Positions 6, 14 and 22 go to calibration where present. All other starts supply training data. Both repeats stay together. The fresh V164 paired panel tests transfer.

## Estimating action value

A branch follows the V160 controller after the intervention. Its [multi-step return](../repeat_lab/credit_fit.py) uses a discount of 0.95 and a trace parameter of 0.8. It includes success, final goal error, action cost and peak neighbor displacement. The causal contrast applies to these two commands, this prefix and this continuation controller. It cannot identify the effect of arbitrary actions.

Each of 64 models resamples complete target layouts and draws one paired execution within each draw. Let $d_i$ be alternate minus original [contact features](../choice_lab/returns.py) and $g_{ij}$ the corresponding return difference for execution $j$. With $s_i$ the sample deviation of the two differences, each model fits

$$
\underset{w}{\operatorname{min}}\quad
\sum_i \frac{(d_i^\top w-g_{ij})^2}{1+(s_i/0.60)^2}
+1.5\Vert w\Vert^2.
$$

Differencing cancels the shared state intercept. Inconsistent repeats get less weight. No individual execution reaches training without its matched repeat. Eligible single comparisons and neighbor commands still appear in the fit report.

## Learning high-friction risk

The safety target is a measured peak displacement above 20 mm for either neighbor, including lift and settling. The classifier uses pre-contact geometry and the estimated friction coefficient. A smooth membership $h=(1+\tanh((\hat\mu-0.355)/0.070))/2$ allows the effect of clearance, prior drift and travel to vary with friction. The learner never receives the scene label or simulator material setting.

The risk ensemble rehearses 209 older layout groups from V148, V152 and the V157 training partition. Each grouped bootstrap draw gives one unit of weight to a layout. A regularized logistic model estimates global risk. Near a previously tried command, each repeated outcome contributes a Gaussian similarity weight alongside one global prediction. This preserves rare repeated failures. The fit file reports Brier scores for eligible target actions overall and for estimated friction at or above 0.355. The small event count limits calibration claims.

## A constrained policy step

Let $C=(1+h)\min(1,\bar p+\operatorname{sd}(p))$ denote exposure from the risk ensemble. The spread is a heuristic uncertainty allowance. For the predicted return and exposure differences $\Delta Q_i$ and $\Delta C_i$, the entropy-regularized two-action policy assigns probability

$$
\pi_i=\sigma((\Delta Q_i-\lambda\Delta C_i)/0.20)
$$

to the alternative. Starting at a price of 0.75, bisection finds the smallest price meeting $\operatorname{mean}_i(\pi_i\Delta C_i)\leq 0.0025$ on the training pairs. The report records projected exposure and the resulting expected changes in measured return and breaches separately. This budget governs the fitted policy on observed pairs. Physical safety still requires independent execution checks.

The online controller uses the learned price to rank feasible third-push target commands. The [V158 margin](CHOICE_RETURNS.md) increases with model disagreement, distance from training and repeat variability. A command cannot earn a bonus if its upper risk exceeds 0.20 or if its exposure exceeds the lowest candidate exposure by more than 0.05. The V148 continuation fee can change by at most 5 mm per candidate. Existing hard vetoes stay active. Other pushes, neighbor actions and singleton target lists keep their prior fee.

Three rounds expand the training memory while rehearsing earlier starts. Candidate margin multipliers are 0.75, 1, 1.5 and 2.5. Calibration rejects any new pass loss, new breach or drop in layout-weighted return. After a rejection the latest accepted checkpoint stays active. If all rounds fail, the final checkpoint remains available for controlled evaluation with eligibility disabled.

A recorded binary choice measures the learner in isolation. In closed loop, the MPC combines that fee with other costs and checks the approach again. The no-credit control restores V148 pricing while keeping risk feedback. The no-risk control removes the V162 exposure price, bonus restriction and new contact-risk input to feedback while preserving inherited guards.

## Reproduce

Use the repository analysis environment. Default commands verify the published artifacts without replacing them.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_evidence_returns.py'
python -B -m evidence_lab.interventions
python -B -m evidence_lab.returns_fit
```
