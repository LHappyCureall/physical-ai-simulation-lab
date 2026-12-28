# V105 and V107 · Can we predict when learned contacts will survive?

[Controller](ANCHOR_CONTROL.md) · [Training evidence](../reference/anchor/learning/training.json) · [Support estimator](../anchor_lab/learn_support.py) · [Offline action values](../anchor_lab/learn_critic.py) · [Actor updates](../anchor_lab/train.py)

A learned proposal faces two different questions. Can even one generated stroke reach a physically verified command queue? Among two strokes that both passed verification, which leads to a better outcome after Franka finishes the task? The support estimator answers the first question before search. The second question drives offline training of the contact generator.

## V105 · Predict feasibility before search

Each V104 post-probe observation supplies one label. A positive means at least one reviewed queue began with a generated command and passed the physical checks. We include rejected searches. A generated command can be feasible while a conventional command wins, or while the eventual execution misses the goal.

The 14 input features use only the observed post-probe state, reset pose, goal, estimated friction and scanned geometry. They describe remaining distance, bearing, motion during the probe, target extent and route clearance. The predictor receives no search results, solver labels or terminal poses at inference.

We fitted a ridge logistic model on layouts 0–21 per V104 family. Each feature is centered and scaled on the fitting subset with a standard deviation floor of 0.15. Five folds group cases by layout index modulo five across all families. A regularized logistic calibration maps out-of-fold scores to probabilities. The low-support threshold of **0.64970** is the lower 27/88 quantile of the calibrated training predictions. This fraction matches the frequency of missing feasible generated commands on the training layouts. The final predictor refits the base logistic model on all 88 training rows.

| V104 population | Layouts | Feasible | Brier ↓ | Constant Brier ↓ | AUROC ↑ | Missing feasible option among flagged layouts |
|---|---:|---:|---:|---:|---:|---:|
| Cross-fitted training scores | 88 | 61 | 0.205 | 0.213 | 0.624 | 9 / 27 |
| Reserved indices 22–26 | 20 | 14 | 0.217 | 0.210 | 0.488 | 2 / 8 |

The constant predicts the training prevalence for everyone. Cross-fitting informed model choice and calibration. Adding six features based on V103 candidate rays lowered cross-fitted AUROC from 0.624 to 0.610 and required an extra sampling pass, so we retained geometry alone. We also inspected an earlier unstandardized baseline on the reserved layouts. Treat this small V104 check as diagnostic. The frozen estimator missed four of the six unsupported cases there. It offers limited evidence of transfer.

When the estimator returns a value below the cutoff and conventional commands exist, the [online controller](../anchor_lab/planner.py) restores the conventional pool. The proposals are still logged. Their feasibility under the skipped review is unknown. All three generator checkpoints use exactly the same support function and cutoff.

## V107 · Conservative value estimates and preference distillation

We reuse the [V103 action coordinates and return](VECTOR_LEARNING.md). The action records the body, steering angle, signed paddle offset and travel after contact. The return credits progress and terminal success and penalizes unnecessary pushes, residual errors and motion of neighbors over the full trajectory. Both actions in each pair use the same archived pre-search observation. Each receives its own simulator return.

For each state and logged action, the critic evaluates six options. They are the observed action, a change of body, two opposite heading and offset perturbations, and two opposite travel perturbations. The five alternatives only regularize action values. No simulator rewards are invented for them. A 71-term linear model uses state, standardized action, quadratic terms and state-action products. We minimize squared error against measured Monte Carlo returns with ridge regularization and the penalty

$$
0.15\sum_i \log\left(\frac{1}{6}\sum_{j=1}^6
\exp\{Q(s_i,a_{ij})-Q(s_i,a_i)\}\right).
$$

A high value on an unsupported perturbation increases this penalty. For feature vector $z$ and regularized regression matrix $H$, the conservative estimate is $Q^- = Q - 0.60\sqrt{z^T H^{-1} z}$. The subtracted term penalizes high leverage. It has no confidence-level interpretation.

For each measured pair, the critic trains without **any** layout sharing its index modulo five, including both arms, the original rollouts and all repeated executions at that index. Define each gap as the alternative minus the repeated action. The teacher probability for the alternative is

$$
p_{teacher} = \operatorname{sigmoid}\left((0.55\Delta R + 0.45\Delta Q^-)/0.45\right).
$$

The actor is the six-component V103 proposal distribution. On paired observations it minimizes negative expected measured return with weight 0.45 and cross-entropy to the teacher with weight 0.35. Both terms use the two logged action densities at temperature 2. Each update also uses 80 replay and 16 fresh observations for reward-weighted cloning and pays a KL penalty of 0.25 relative to the previous checkpoint. The critic stays offline. The deployed controller draws contacts from the distilled actor and verifies their dynamics.

The matched `norl` control starts from the same V103 actor. It shares the measured examples, reward-weighted cloning, optimizer draws, KL penalty and retention test. It omits both new paired objectives. The comparison therefore includes the combined effect of the direct gradient and distillation. It cannot identify their effects separately.

## Which signals improved?

Round one adds 172 executed V104 second pushes and 24 actions from the 12 V104 continuation pairs to the 2,045 previous fitting examples. Round two adds [48 actions from the 24 V105 pairs](../reference/anchor/explore/results.json). Seventeen of those layouts previously had no verified queue starting with a generated command. Repeating the archived action produced 15 passes and the alternative produced 17, including five gains and three losses. Repeating the original choice also changed three pass flags compared with the original archive.

Each round runs 120 updates. Both passed the [V103 retention checks](../vector_lab/train.py) on 188 reserved examples. The latent KL values were 0.0119 and 0.0209. The final cross-fitted critic favored the higher-return branch on 59 of 102 training pairs before any measured return entered the teacher for that pair.

| Proposal density | Expected return, 102 fitting pairs | Expected return, 24 newest pairs | Higher-return action favored, all 102 | Historical test NLL |
|---|---:|---:|---:|---:|
| V103 seed | 0.25713 | 0.44735 | 58 | 3.25663 |
| Matched control | 0.25529 | 0.45465 | 54 | 3.26432 |
| Paired update and distillation | 0.26076 | 0.45589 | 55 | 3.27290 |

The first two columns are the expected return when drawing between the two executed options using the generator densities. Equal weighting gives 0.24431 and 0.43729. The training objective rose slightly, while the frequency of choosing the better action by maximum density fell relative to V103. Only 29 of 102 comparisons had different binary outcomes. On 288 held-back historical actions, negative log density rose slightly and the conservative critic's return RMSE was 0.848. These results do not establish a closed-loop improvement.

## Independent V108 observations

The [checkpoint audit](../reference/anchor/policy.json) reconstructed 108 post-probe decisions. The threshold excluded learned candidates on 25 layouts. Their online feasibility fields remain empty. Of the 83 searches admitting generated commands, 57 found at least one feasible generated option. Over those 83 searches, the feasibility Brier score was 0.224 compared with 0.215 for the constant V104 training prevalence. This restricted comparison is conditional on admission.

The [shadow search](../reference/anchor/shadow.json) evaluates the excluded candidates offline from the same RGB-D observations. It supplies a separate feasibility label without changing any recorded action. The [controller study](ANCHOR_CONTROL.md) distinguishes these recomputed decisions from the physical restart experiments.

We regenerated candidate sets with the seed, control and deployed checkpoints on exactly the same observed states. A match requires the same body, less than 1 mm difference at both endpoints and less than one 240 Hz tick difference in duration. Every deployed candidate is compared with the closest option in the other set. Multiple proposals may share a match.

| Comparison checkpoint | Unmatched deployed proposals on all 108 searches | Unmatched on 83 admitted searches | Unmatched generated commands actually issued |
|---|---:|---:|---:|
| V103 seed | 1,679 / 1,728 | 1,289 / 1,328 | 35 / 36 |
| Matched control | 387 / 1,728 | 245 / 1,328 | 4 / 36 |

The four generated commands lacking a control match came from Low 012, Low 026, West 024 and East 014. Differences in candidate sets cannot determine what the other controller would have executed. That requires a separate run.

The offline critic scored 105 executed second pushes, including conventional commands. Its mean conservative value was 0.292 against a mean measured return of 0.434. Mean absolute error was 0.626 and RMSE was 0.719. These values were computed after capture and did not affect the search.

## Reproduction

Start with the archived V104 paired and restart recordings, earlier training data through V103 and the audited V105 exploration panel. Use a single CPU thread. The last command additionally requires the V108 primary captures. The default commands reconstruct and verify saved files. For a new output tree append `--publish` to the training and audit commands.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m unittest discover -s tests -p 'test_anchor_train*.py'
python -m anchor_lab.train
python -m anchor_lab.learn_audit reference/anchor
```
