# V101 and V103 · Which contacts reach the planner?

[V104 controller](VECTOR_CONTROL.md) · [Sampler](../vector_lab/learn.py) · [Training](../vector_lab/train.py) · [Frozen inputs and scores](../reference/vector/learning/training.json)

V100 could change the price of a verified second push. It could not select a stroke that the hand-designed generator never proposed. Here a learned density proposes up to sixteen new contacts after Franka probes the target. The existing and learned candidates compete for the same dynamics budget. A generated command still has to clear the geometric screen, survive the dynamics shortlist, pass multi-material verification and win the final ranking.

## How a proposal becomes a stroke

1. Observe the bodies after the probe. The inputs are the RGB-D pose estimates at reset and after the probe, the scanned tile centers, the goal and the friction estimate. The network receives no later images, hidden material labels, solver outcomes or scenario index.
2. A 24-unit tanh network predicts six mixture logits and six three-dimensional means. Four components move the target. Two nudge the neighbor closest to the goal. This restriction matches the historical support. The other neighbor still participates in collisions and the displacement constraint.
3. Each component describes heading relative to a reference direction, signed offset normal to the stroke and travel **after** first contact. A target stroke points nominally toward the goal. A nudge points away from it. The table gives the origin and scale used to standardize each coordinate.

| Body | Reference travel | Angular scale | Offset scale | Travel scale |
|---|---:|---:|---:|---:|
| Target | Current distance capped at 124 mm | 0.36 rad | 18 mm | 31 mm |
| Neighbor | 13 mm | 1.05 rad | 24 mm | 5 mm |

The diagonal standard deviations in standardized units are 0.52, 0.64 and 0.56. Training inverts recorded commands by intersecting the line of motion with the expanded scanned footprint. The signed offset is positive on the left of the ray direction. Duration follows the existing stroke rule.

At inference the [ray screen](../reach_lab/contact.py) checks the mean and six fixed Gaussian perturbations with their negatives for each enabled mode. The steering deviation is bounded by 1.46 radians, the absolute offset by 35 mm and contact travel by 4–124 mm for the target or 4–18 mm for a neighbor. The screen rejects an obstructed descent, a miss, a direct strike on another body or an out-of-workspace stroke. Within each mode the first surviving sample has priority twice its mixture mass. Subsequent priorities divide that mass by 1.5, 2.5 and so on. We sort across modes and deduplicate saturated strokes. These deterministic samples are proposals for MPC. The raw network likelihood is defined before clipping, geometric rejection and selection.

## Actual branch returns

The [loader](../vector_lab/learn_data.py) checks archived SHA-256 hashes, the selected feasible commands, fork identities, restored start states, probe actions and goals. Both options at each fork use the same archived post-probe observation. Their labels come from the corresponding simulation runs through the final push. A continuation can stop early or change later actions.

The reward uses the [V100 second-push definition](TANDEM_LEARNING.md). It discounts progress and the terminal outcome by 0.94, charges for extra strokes and drift breaches, then incorporates absolute along-line and cross-track miss and peak neighbor displacement. For two actual branch returns $R_a,R_b$ and standardized log densities $l_a,l_b$, define

$$
p_a = \frac{\exp(l_a/2)}{\exp(l_a/2)+\exp(l_b/2)}, \qquad
L_{pair} = -p_a R_a -(1-p_a)R_b.
$$

The exact derivative with respect to $l_a$ is $-p_a(1-p_a)(R_a-R_b)/2$. Equal measured returns give zero direct gradient. This objective compares **only the two replayed actions**. It does not estimate the return of unexecuted proposals or differentiate through Franka, the contact solver or the final MPC selection.

| Stage | New actions for weighted cloning | Pairs for direct gradients |
|---|---:|---:|
| Seed, 440 updates | 1,738 V60–V96 second pushes | 0 |
| Round 1, 100 updates | 259 V97 and V100 examples | 32 V97 restarts and 10 V100 follow-ups |
| Round 2, 100 updates | 48 actions from 24 [V101 queries](../vector_lab/explore.py) | The previous 42 plus all 24 new pairs |

Layouts 0–21 in each historical family supply training data. IDs 22–23 are reserved for retention and 24–26 for descriptive testing. A pair, both original controllers and all repeated executions stay with their source layout. Two of the 12 V100 follow-ups therefore stay out of training. None of the V104 layouts enter optimization.

Each update minimizes negative log density weighted by normalized $\exp(0.55R)$ on the cloning batch. Both continual rounds draw 80 replay and 16 new samples per step and add $0.55 L_{pair}$ averaged over available training pairs. The model also pays 0.18 times the KL divergence from the previous checkpoint over the joint latent component and standardized action. The [control checkpoint](../reference/vector/learning/control.npz) sees exactly the same data, rewards, draws, cloning objective and KL penalty, with zero direct gradient from the paired objective.

A round rolls back if the 172 retained examples show a mean negative log density increase above 0.12, a target-versus-neighbor Brier increase above 0.015, or joint latent KL above 0.30. This checks drift in the historical action distribution. Closed-loop qualification and promotion have separate criteria.

## What did the updates change?

The [24 queried V101 layouts](../reference/vector/explore/results.json) produced 9 passes for the repeated command and 14 for the alternative, with eight gains and three losses. On six layouts, merely restoring and repeating the archived command changed the pass flag. The largest change in an object's final position on repeat was 48.91 mm. The comparisons below use the two restored returns, never the original run as the factual label.

| Model | Soft return on all 66 fit pairs | On the 24 V101 fit pairs | Higher-return action favored, all 66 | Historical test NLL |
|---|---:|---:|---:|---:|
| Seed | 0.21824 | 0.19353 | 38 | 3.28361 |
| Matched cloning control | 0.21652 | 0.18261 | 40 | 3.24157 |
| With paired gradient | 0.22288 | 0.18916 | 41 | 3.24484 |

The updated density put more weight on better actions than the matched control on average. The seed had the highest soft return on just the 24 new pairs. Only 17 of 66 pairs crossed the binary pass threshold. These return columns measure the training objective on observed alternatives, so they cannot establish higher closed-loop success.

The last column gives mean negative log density on 264 reserved historical executions. Both updates passed retention, with latent KL of 0.01390 and 0.00888. The paired gradient produced slightly worse historical likelihood than the cloning control. The learned samples still face the full planner and its physical checks.

## Did these differences reach the arm?

The [independent proposal audit](../reference/vector/policy.json) reuses the actual 108 post-probe observations. For each deployed sample it looks for **any** candidate from the comparison checkpoint that addresses the same body, starts and ends within 1 mm and differs in duration by less than one 240 Hz tick. This is a directional set comparison. Multiple samples can share a match.

| Comparison checkpoint | Its neighbor proposals | Deployed proposals without a match | Selected generated strokes without a match |
|---|---:|---:|---:|
| Seed | 225 | 1,722 / 1,728 | 46 / 46 |
| Matched cloning control | 238 | 345 / 1,728 | 6 / 46 |

V104 generated 242 neighbor proposals among its 1,728 samples. The arm used a generated stroke on 46 layouts. Of those strokes, 40 had a near-equivalent in the control set before dynamics screening. The other six occurred on Low 024, High 006 and West 010, 011, 012 and 025. This last group includes both executed generated neighbor pushes, [West 010](../reference/vector/paired/west/full-010.json) and [West 011](../reference/vector/paired/west/full-011.json), where final misses exceeded 100 mm. A checkpoint swap can also change the shortlist, later observations and the selected command. This comparison alone cannot tell which alternate commands would execute.

On the 46 layouts where a generated stroke was selected, V104 passed 25 times and V46 passed 26. That subset depends on V104's own decisions. The [physical ablations](VECTOR_RESULTS.md) run the control policy separately and address a different question.

## Can proposal density pick the better branch?

The [12 independent restart pairs](../reference/vector/branch_policy.json) compare one generated and one conventional second push on each layout. We grouped the measured returns by **proposal source**. Six of the generated actions were the original planner choice and six were alternatives. Both sources passed six times. Four layouts passed under both actions, four under neither and two exclusively under each source. Generated actions had higher returns on six layouts and averaged 0.24240, versus 0.09558 for conventional actions. The difference in means reflects the sizes of the gains and losses.

We also evaluated the training objective on these same two executed options per layout. This computes the expected return under a hypothetical draw weighted by each model's density. It holds the two recorded returns fixed.

| Weighting | Expected return | Higher return favored |
|---|---:|---:|
| Equal weights | 0.16899 | No preference |
| Seed | 0.07797 | 5 / 12 |
| Matched cloning control | 0.06567 | 5 / 12 |
| With paired gradient | 0.06508 | 5 / 12 |

All three checkpoints assigned higher density to the failing stroke on **all four** pass/fail disagreements. These were Low 001, Low 002, Low 003 and East 003. For example, [Low 001](../reference/vector/paired/low/full-001.json) put only 30.8% of the two-option weight on the generated alternative. Its restored return was 1.093 compared with −0.898 on the repeated stroke.

These twelve layouts deliberately favor feasible alternatives with different proposal sources. They offer no evidence that the extra gradient improved out-of-sample ranking, and they cannot estimate average success over arbitrary layouts. The system keeps dynamics verification and MPC ranking after proposal generation.

## Reproduction

Use the archived captures through V100 and the completed, audited V101 exploration panel. Run from the repository root with a single CPU thread. The default commands check the published files. Add `--publish` to a stage only in a fresh output location after its required captures are ready.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_vector_train*.py'
python -m vector_lab.train
python -m vector_lab.learn_audit reference/vector
python -m vector_lab.learn_audit reference/vector --forks
```
