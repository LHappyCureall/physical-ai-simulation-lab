# V152 · Learning from two continuations of the same physical history

[Intervention runner](../belief_lab/forks.py) · [Learner](../belief_lab/returns_fit.py) · [Value update](../belief_lab/returns.py) · [Training pairs](../reference/belief/returns/fit.json) · [Online MPC](../belief_lab/planner.py)

A second push can put the target nearer the goal while leaving too little room for a later correction. The training signal here measures where the controller actually ended up after replanning and whether either neighbor ever crossed the limit. Both choices run in Isaac Sim.

## How the pairs were collected

Each of the four [V148](REPEAT_RESULTS.md) test families supplied six archived starts. We considered only full-controller episodes with at least two pushes and a distinct, feasible alternative on the same body. We prioritized failures and broke ties by layout index. Each family’s last selected layout was reserved for a four-pair check. The other 20 pairs were used for fitting. Because this is a targeted sample from a previous experiment, the [V152 independent panel](BELIEF_CONTROL.md) uses fresh starts.

We reconstructed each probe from its nine-axis position targets at 240 Hz. Both continuations had to match the recorded joints, tool center, body states, impulse histories, checkpoint readbacks and first two observations. The reconstruction uses the original decision images through the probe. Descent, contact, lift and subsequent pushes use new observations. All 48 continuations passed the probe checks. This establishes identical recorded starts. Future rendered frames and closed-loop trajectories can diverge.

The nominal command was the original V148 proposal. We chose the alternative with the largest Euclidean difference in the four start and end coordinates among feasible, unblocked commands on that body. We required at least 2 mm separation in that four-dimensional space. We counterbalanced execution order, retained the preflight veto and excluded any pair with a substituted or unexecuted command. All 24 pairs were eligible. The two branches used V148 for the remainder of the episode. They differ in one assigned command and can subsequently choose different actions. Of the training pairs, 17 concerned the target and three concerned a neighbor. All four check pairs concerned the target.

## Multi-step credit

For a trajectory ending with target error $d$ mm and maximum neighbor displacement $m$ mm, the final reward is

$$
G_T = [d \le 10 \land m \le 20] - 0.5\min(d/50,1) - 0.02 - \eta[m > 20].
$$

The multiplier $\eta$ comes from the inherited constrained policy. Earlier executed commands receive the [V148 forward-view return](../repeat_lab/credit_fit.py) with discount 0.95 and trace parameter 0.8. The bootstrap uses the next executed action's V148 value after the inherited risk charge. A stop contributes no fictitious action. Any breach during the entire trial, including a withdrawal, enters the final reward.

The critic uses ridge regression to predict the residual between these returns and the logged baseline value. Each trajectory has unit weight regardless of how many remaining moves it used. There are 133 executed post-probe training actions. The actor fits a two-action softmax to the observed returns of the first fork, with a penalty of 0.18 times divergence from uniform and an L2 weight penalty of 0.04. The 300 gradient updates use step size 0.18. [Tests](../tests/test_belief_control.py) check the analytic gradient against finite differences.

| Historical sample | Choice | Passes | Breaches | Mean return |
|---|---|---:|---:|---:|
| Train, 20 | Nominal | 3 | 1 | −0.187 |
| Train, 20 | Alternative | 7 | 2 | −0.061 |
| Train, 20 | Actor preference | 6 | 1 | −0.034 |
| Check, 4 | Nominal | 2 | 2 | −0.121 |
| Check, 4 | Alternative | 1 | 1 | −0.327 |
| Check, 4 | Actor preference | 1 | 2 | −0.292 |

The actor preference rows select one recorded continuation per pair using only its second-command logit. These rows are a diagnostic of the learned ranking, including the three neighbor pairs during fitting. The small held-out set shows a loss. The closed-loop experiment therefore also measures the combined planner and a V148-value ablation on separate layouts.

## How the model changes a plan

The online update applies only to target candidates. The actor contributes on push two. The critic can contribute on any post-probe push. Both are centered over the available target candidates. Their sum passes through a hyperbolic tangent, scaled by 0.30 and added to the previous gain, which remains clipped to [−1, 1]. The inherited value-to-cost mapping and collision vetoes remain active.

The additional risk fee is bounded by 4 mm in planning cost. It increases with the measured displacement of neighbors, estimated vision noise and missing observations at the end of the previous stroke. Each candidate pays according to its predicted breach probability, forecast peak displacement, extreme rotation probability and disagreement between the momentum hypotheses. The controller uses no measured future outcomes. The weights of the fee are fixed design choices. Only the models supplying its inputs were learned.

The score report separately counts changes to the preferred candidate when the new value or fee is removed from the same search. A changed ranking may be superseded by the visual descent check. The physical ablations rerun full episodes and therefore test a different question.

## Reproduce

From a checkout containing the archived traces, run `python -B -m belief_lab.returns_fit` to validate the histories, rebuild the actor and critic, and compare both with their published weights. To execute a new set of branches, choose an unused directory. Keep it separate from the archived inputs.

```powershell
$sim = 'C:/omninverse/python.bat'
$model = 'reference/rescue/learning/weights.npz'
$root = 'runs/new152-branches'
if (Test-Path $root) { throw 'Choose a fresh directory' }
foreach ($s in 'low','high','west','east') {
    & $sim -B -u belief_branch.py --model $model --split $s --out "$root/$s" --renders 6
    if ($LASTEXITCODE -or (Get-Content "$root/$s/complete.txt" -Raw).Trim() -ne 'OK') { throw $s }
}
python -B -c "from pathlib import Path; from belief_lab.returns_fit import read_panel,solve; pairs,_=read_panel(Path('$root')); print(len(pairs),solve(pairs))"
```
