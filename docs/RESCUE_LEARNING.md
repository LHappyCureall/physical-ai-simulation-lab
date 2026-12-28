# V110 · Learning from withheld contacts

[Controller](RESCUE_CONTROL.md) · [Training records](../reference/rescue/learning/training.json) · [Source checks](../rescue_lab/learn_data.py) · [Support estimation](../rescue_lab/learn_support.py) · [Actor updates](../rescue_lab/train.py)

## What would a rejected search have found?

[V108](ANCHOR_LEARNING.md) withheld learned proposals on 25 of 108 starts. Counting those cases as infeasible would have rewarded the classifier for its own decision. The [shadow search](../reference/anchor/shadow.json) reopened the same 25 pools at the archived observations and verified feasible learned options on 22. The original logs retain the missing labels. Training joins the shadow labels by source layout after checking observation identity, support score, prior admission decision and hashes.

The support target is whether **any** reviewed, physically feasible queue begins with a generated action. A queue may qualify even if it loses on cost or would miss the goal in execution. Only executed actions contribute reward targets.

| Source | Layouts | Positive labels | How the label is obtained |
|---|---:|---:|---|
| V104 training indices 0–21 | 88 | 61 | Original verification |
| V108 admitted searches | 83 | 57 | Original verification checked against the replay archive |
| V108 withheld searches | 25 | 22 | Reopened search at the original observation |
| V108 ablations | 12 | 9 | One open-pool control per layout |
| Total | 208 | 149 | One label per historical start |

## A prediction before shortlisting

The [classifier](../rescue_lab/learn.py) can use the previous 14 geometry and friction features and 11 summary features from the cheap dynamics sweep. These include how well the best two learned strokes score against the best conventional option and how many learned proposals make the top eight. The scores are in millimeters, rounded to two decimal places, before shortlisting. No acceptance flags, verified queue scores, commands selected later or terminal states enter the predictor.

We compare regularized logistic models using the geometry features, the sweep statistics, both groups and a smaller set of relative score margins. Five folds hold out the same layout indices modulo five across sources. A second logistic fit calibrates the resulting held-back logits. A signed slope lets the fit shrink or reverse a poor ranking. Model choice uses mean squared probability error, also called Brier score. The final fit selected the sweep statistics alone. Its calibration slope was −0.428, a warning that the original ranking was unreliable. The cutoff of 0.70983 is the lower 59/208 quantile of those calibrated training scores.

For a transfer check we repeated selection and calibration separately with each family held back across all sources. Pooling the 208 held-back predictions gave AUROC 0.438 and Brier 0.206. A constant based on the remaining families scored 0.205. The classifier flagged 44 starts, including 17 of the 59 cases lacking a feasible learned option. This test offers little evidence for using the classifier to discard actions.

In V112 a low estimate can **add up to eight shortlist positions**, with preference for conventional strokes. Every already admitted proposal stays in the shortlist. All first searches have observable feasibility labels, including searches that use this expansion. If the primary review rejects all queues, the separate short-contact retry has its own record. Its result cannot change the original feasibility label.

## What the continued updates learn

The starting actor is the frozen V108 generator. The [12 V108 restart pairs](../reference/anchor/forks/results.json) reverse proposal admission. Each branch uses its own correctly verified candidate pool. The [24 V109 queries](../reference/rescue/explore/results.json) compare different first commands within a single recorded V108 pool on disjoint layouts. They share the same post-probe observation. Each return comes from a separate execution followed by replanning.

We kept the historical retention and test partitions through V104. All V108 records are now training data. The first update combines 2,289 historical examples with 273 second pushes from V108 paired and ablation runs and 24 actions from its restart pairs. The second adds 48 V109 branch actions. There are 114 measured pairs in the first round and 138 in the second. V112 evaluation starts are excluded.

Both rounds use the [V107 conservative critic and distillation objective](ANCHOR_LEARNING.md). The critic evaluates logged actions against regularizing perturbations, with a penalty for high leverage. Its predictions for each training pair exclude the corresponding layout index fold across all sources. The actor receives a teacher preference from these scores and actual branch returns, a direct paired-return gradient, reward-weighted cloning and a KL penalty against the previous actor. Each round runs 120 updates. The retention checks compare historical likelihood, target-versus-neighbor Brier score and latent KL before committing a round.

| Checkpoint | Role |
|---|---|
| `weights.npz` | Updated generator and V110 support model |
| `seed.npz` and `control.npz` | V108 actor with V110 support recorded. The physical `nolearn` control also disables shortlist expansion |
| `clone.npz` | Offline diagnostic updated on the same actions and rewards without the two paired objectives |

The physical control jointly changes actor weights and expansion. It cannot isolate distillation. Fixed-observation checkpoint comparisons measure candidate overlap only. They do not supply new execution outcomes.

## What changed in training?

Both updates passed the 188-example retention check. Latent KL was 0.0117 after the first round and 0.0125 after the second. The final cross-fitted critic assigned higher conservative value to the better measured action on 71 of 138 pairs. Of the 138 pairs, 41 differed in binary success.

| Actor | Expected return on 138 training pairs | Expected return on 24 V109 pairs | Better action favored on all pairs | Historical test NLL |
|---|---:|---:|---:|---:|
| V108 | 0.31120 | 0.54593 | 73 | 3.27290 |
| Updated without paired objectives | 0.30989 | 0.54358 | 77 | 3.27449 |
| Full update | 0.31386 | 0.54584 | 76 | 3.28385 |

The return columns weight each recorded pair of measured outcomes by a two-option distribution derived from the actor's log densities. Uniform weighting gives 0.30164 and 0.54467 respectively. V110 improved the full training objective slightly and was virtually unchanged on the newest pairs compared with V108. The negative log density on 288 reserved historical actions rose slightly. These figures cannot establish an improvement in closed-loop control.

The V109 experiments illustrate the trade-off. The original command passed 18 of 24 restarts with no drift breaches. Its alternative reduced mean final error from 13.42 mm to 8.86 mm but breached the drift limit three times and passed 17 of 24. Repeating the original command changed one pass flag relative to the V108 archive.

## Independent V112 replay

The [checkpoint audit](../reference/rescue/policy.json) reconstructed all 108 second-push searches. Each search proposed 16 learned actions. The 1,728 proposals included 256 neighbor nudges. In 69 searches, at least one verified queue began with a generated command. The controller selected one in 51. All 108 starts reached a second push. On [High 010](../reference/rescue/paired/high/full-010.json), a retry supplied the second command after the initial search failed. Its primary feasibility label remains negative.

The estimates ranged from 0.686 to 0.743 and averaged 0.718. The observed support rate was 0.639. AUROC was 0.408 and Brier was 0.2383, compared with 0.2367 for the historical prevalence. The threshold expanded 17 searches, including 11 with a feasible generated option. Of the 39 unsupported initial searches, 33 were above the cutoff. Because expansion changes the pool under review, these are outcomes of the deployed rule. They cannot establish whether the same actions would pass under a different budget.

| Alternative generator on the same observations | Deployed proposals without a close match | Executed generated commands without a close match |
|---|---:|---:|
| V108 prior | 1,470 / 1,728 | 38 / 51 |
| Updated without the paired losses | 358 / 1,728 | 6 / 51 |

Matching requires the same body, less than 1 mm displacement at each endpoint and a duration difference below one 240 Hz tick. We match each deployed proposal to its closest alternative before screening. A single alternative can match several deployed proposals.

The six executed actions lacking a match in the offline clone occurred on Low 001, Low 012, High 004, High 022, East 000 and East 011. V112 passed all six and V46 passed five. The group is small and selected by V112's own decisions. The clone did not execute those trajectories, so these six results do not identify a benefit from paired training.

The conservative critic scored the issued commands offline. It predicted a mean return of 0.296 against 0.509 measured, with mean absolute error 0.641. It trained the proposal distribution but did not enter online ranking.

## Reproduction

Use the historical archives through V108, its shadow and restart evidence, and the audited V109 captures. Run at the repository root. The last command also needs the V112 paired recordings. The default commands verify saved files. Use `--publish` for training or auditing only with an empty destination.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_rescue_train*.py'
python -m rescue_lab.train
python -m rescue_lab.learn_audit reference/rescue
```
