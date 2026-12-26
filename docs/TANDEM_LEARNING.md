# V97–V100 · Which second push leaves a path to the goal?

[Controllability model](../tandem_lab/learn.py) · [Observed labels](../tandem_lab/learn_data.py) · [Policy optimization](../tandem_lab/train.py) · [Training log](../reference/tandem/learning/training.json) · [Checkpoint audit](../tandem_lab/learn_audit.py)

The V96 controller could start correcting sideways motion on the third push. Its [branch study](LATERAL_LEARNING.md) exposed a problem with learning from later actions. Only one of twelve directional comparisons separated the two execution returns by more than 0.1. V97 moves the intervention to the second push. Franka has just probed the target and still has up to three actions after the disputed contact.

## Explore after the probe

For each of four V96 families, the [explorer](../tandem_lab/explore.py) searches the archived second-push finalists for another feasible first command. It prioritizes switching the contacted body, then the smallest increase in recorded cost. It picks eight layouts per family from the fitting indices, without reading their task outcomes. Each physical comparison runs both the original and alternative command after restoring the same measured state. The remaining actions use V96 with fresh RGB-D feedback. The simulator can produce different continuations when a snapshot is restored.

The loader checks the original file hashes, intervention tick, selected command, candidate pool, initial push, goal and matched rigid-body state. The archived RGB-D observation and material estimates from just before the intervention supply the input. The fresh trajectory supplies the outcome. Every comparison remains in the partition of its source layout.

## Predict the rest of the episode

At push two each candidate receives five predictions. A sigmoid estimates joint success probability. Three softplus outputs estimate absolute final errors along and across the reset-to-goal line and the largest neighbor displacement over the whole episode. The last output estimates the discounted return from this decision. The geometry heads learn in units of 20 mm. All three distances in the recorded `forecast` array are in millimeters.

The 39 input fields include the [V93 lateral features](../lateral_lab/learn.py), probe displacement, distances from both predicted neighbors to the target's remaining route, displacement under alternative material hypotheses and the paddle's lever arm. A shared tanh layer has 24 units. The measured terminal state is used only for supervision. A high success estimate is conditional on the subsequent controller and reflects its ability to recover. It cannot certify reachability.

Let $x,y,d$ be the absolute longitudinal and lateral errors and maximum neighbor displacement, each divided by 20 mm. Let $a=\min(x,2)$, $b=\min(y,2)$ and $c=\min(d,2)$. If the arm executed $N$ pushes including the probe, the label for the second-push return is

$$
G_2=G_{\mathrm{task},2}-0.94^{N-2}(0.08a+0.10b+0.08c).
$$

The [task return](../budget_lab/train.py) already rewards progress and a joint pass, charges a per-push cost and penalizes a neighbor breach. A physical pass requires the target within a 10 mm disk and both neighbors within 20 mm of their respective starts throughout the trial. The additional terminal penalties distinguish two failures or successes with different residual error and safety margins. They do not change the pass criterion.

## How the model affects MPC

For each feasible option use two values, $-\hat p+0.20\hat x+0.24\hat y+0.24\hat d$ and $-\hat G_2$. Center each over feasible options, clip it to [−1, 1] and multiply by 3 mm and 2 mm respectively. Add these two costs only on push two. They vanish if only one option survives. The [planner](../tandem_lab/planner.py) applies its geometric and drift-reserve terms separately and retains the physical feasibility check. Examine `plans[1].horizon.tandem.rows` for all recorded predictions and costs.

For a training comparison the soft policy assigns probability $p_a=\sigma((C_b-C_a)/0.005)$ to arm $a$. Each $C$ is the archived base cost in meters plus the two learned terms centered on the pair. We add the direct loss $-0.18[p_aG_a+(1-p_a)G_b]$ to cross entropy for success, Huber losses for the three geometry labels and squared error for return. The two execution returns are measured through termination. The [gradient tests](../tests/test_tandem_train.py) check the clipped two-arm expectation and derivatives through the shared network. The full online decision can also include V98 rotation and geometric costs. Its finalist set can be larger than two.

## Two updates with retention checks

Each historical layout belongs to a single partition. The first 22 indices per family are for fitting, indices 22–23 for retention checks and 24–26 for historical testing. Both controllers and all related interventions share the same assignment. Of 2,160 historical primary trials, 2,131 executed the second push. The 72 restored arms contribute another 72 observations. Each row below is a single action with its own realized outcome.

| Source | Fit | Retain | Historical test |
|---|---:|---:|---:|
| V60 through V84 paired | 1,215 | 109 | 166 |
| V88 and V92 paired | 348 | 30 | 48 |
| V92 physical restarts at push two | 6 | 2 | 0 |
| V96 paired | 175 | 16 | 24 |
| V97 exploration on V96 fitting layouts | 64 | 0 | 0 |
| Total | 1,808 | 157 | 238 |

The first checkpoint uses 340 Adam steps on V60–V84, fitting terminal outcomes with zero weight on the direct branch loss. Each update then takes 120 steps with 80 historical and 16 more recent examples sampled with replacement. The first update adds 354 examples and uses three training pairs from V92. The second adds 239 examples and uses all 35 training pairs. Both include the branch loss at every step. The no-gradient control repeats the same data order with zero weight on the direct loss. It still learns from each individual execution.

Rollback triggers if the retention Brier score increases by more than 0.01, return RMSE rises by more than 0.015, or any of the three geometry MAEs increases by more than 0.40 mm. The second check adds V96 retention layouts. Each checkpoint is compared with its predecessor on the same panel.

Both updates passed these checks. In the first round the retention Brier score rose from 0.18349 to 0.18462 and return RMSE decreased from 0.74891 to 0.74166. In the second, the Brier score fell from 0.17736 to 0.17672 and return RMSE rose from 0.71603 to 0.71639. These checks only decide which weights to keep for evaluation. The [policy promotion gate](../tandem_lab/promotion.py) separately decides which controller to run.

### Signal from the 32 new comparisons

The [physical audit](../reference/tandem/explore/results.json) identified 19 cases where the two commands acted on different bodies. The original command passed 18 times and the alternative passed 19 times. In five cases their verdicts differed. Three favored the alternative. Even repeating the original choice changed eight verdicts relative to the archived primary runs. Resumption variability is large enough to complicate attribution.

Sixteen pairs differed in discounted return by more than 0.1. The weighted two-arm objective on these 32 training pairs gave mean return 0.29168 before the updates, 0.29182 with the control and 0.29189 with V100. Greedy selection gave 0.28218 in all three cases, with each checkpoint selecting two alternatives. A small rise in expected training return did not establish a control gain.

### Historical test

The 238 held-out second pushes include 121 joint passes. The table scores predictions on the same logged commands. Geometry columns show mean absolute error in millimeters.

| Checkpoint | Brier | Along | Across | Peak drift | Return RMSE |
|---|---:|---:|---:|---:|---:|
| Pretrained | 0.21568 | 7.159 | 5.781 | 4.034 | 0.79281 |
| Updates without direct branch loss | 0.20813 | 7.168 | 5.739 | 4.035 | 0.77830 |
| V100 | 0.20808 | 7.168 | 5.738 | 4.032 | 0.77816 |

Most of the observed improvement over pretraining also appears in the control. Performance varied across cohorts. On the 24 held-out V96 commands the V100 Brier score reached 0.26544, compared with 0.26475 for the control. This motivates a separate test on new shapes.

## Independent checkpoint tests

The [frozen audit](../reference/tandem/policy.json) records forecasts for 106 V100 commands on push two across 108 independent layouts. Two trajectories never executed a second command and have no action label. All checkpoints receive the same observation and candidate when scoring an executed action. The audit also reports 108 V46 second pushes in a separate panel.

| On the V100 actions | Pretrained | No direct branch loss | V100 | V100 minus pretrained, 95% interval |
|---|---:|---:|---:|---:|
| Brier score | 0.16080 | 0.15422 | 0.15407 | −0.00673 [−0.01442, +0.00055] |
| Along-line MAE, mm | 5.315 | 5.025 | 5.025 | −0.290 [−0.545, −0.056] |
| Lateral MAE, mm | 4.980 | 5.067 | 5.064 | +0.084 [−0.128, +0.285] |
| Maximum drift MAE, mm | 3.959 | 3.903 | 3.901 | −0.058 [−0.124, +0.008] |
| Return RMSE | 0.70097 | 0.68622 | 0.68586 | −0.01511 [−0.02615, −0.00344] |

The intervals use 5,000 paired draws of whole layouts within family. They describe each metric separately. Along-line and return errors decreased relative to pretraining. Their intervals excluded zero, while the lateral point estimate rose. Every interval comparing the final checkpoint with the matched no-gradient control included zero. These comparisons support a benefit from updating on recent observations, with no clear extra gain from the direct branch objective on this panel.

### Which decisions depended on learning?

For each recorded feasible pool, the audit retains the original angular fees, including zeros when the planner skipped rotation inference. It also holds the geometric and drift-reserve costs fixed. A new checkpoint could in principle change the angular shortcut. No rescored skipped decision had a winner within 2 mm of its runner-up, the largest gap the bounded angular term can bridge.

| Rescoring intervention | Changed queues | Changed first commands | Changed bodies |
|---|---:|---:|---:|
| Replace V100 with pretrained weights | 1 | 1 | 1 |
| Replace V100 with the no-gradient control | 0 | 0 | 0 |
| Remove both learned second-push terms | 4 | 2 | 0 |

On [East 010](../reference/tandem/paired/east/full-010.json) the pretrained model selected a target push. Both updated models selected a neighbor push. V100's winning margin was 0.0226 mm in cost units. The final target missed by 17.81 mm along the line and 17.82 mm across it. Removing both learned terms changed the first command on [High 000](../reference/tandem/paired/high/full-000.json) and [High 018](../reference/tandem/paired/high/full-018.json). Both V100 trials passed. Rescoring establishes which commands changed. It supplies no physical outcome for the unexecuted choices.

## Reproduction

Use the source trajectories through V96 and all completed V97 exploration captures. The first training command rebuilds examples, runs both updates and compares the three resulting checkpoints with the stored files. The rehearsal reconstructs the soft objective from the 32 exploratory pairs. The last command verifies the independent panel. For fresh output directories add `--publish` once to training after exploration, then to the checkpoint audit after primary testing.

```sh
python -m unittest discover -s tests -p "test_tandem_train*.py"
python -m tandem_lab.train
python -m tandem_lab.learn_audit --rehearsal
python -m tandem_lab.learn_audit reference/tandem
```
