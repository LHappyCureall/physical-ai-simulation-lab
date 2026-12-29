# V134 · Learning where to end the third push

[Measured branches](../reference/pivot/branches/audit.json) · [Policy](../pivot_lab/actor.py) · [Training](../pivot_lab/actor_train.py) · [Training receipt](../reference/pivot/learning/training.json) · [Weights](../reference/pivot/learning/weights.npz)

In [V132](FOCUS_RESULTS.md), eight of the 14 regressions first showed a contact difference over 1 mm on push three. A time step with a different command can also reflect an earlier disturbance. To test a shift directly, the policy uses [V133](../pivot_lab/branches.py) continuations from one measured post-second-push state per historical layout.

## Three actions with physical feedback

Each state offers three endpoints. Keep the old command, or shift its end point by 4 mm to the right or left perpendicular to the nominal motion. The contact start and duration stay fixed. Franka performs the intervention under the inherited feedback law and replans any remaining actions with V132. A group contributes to training only if all three interventions were applied. This avoids counting a withdrawn or substituted push as a failed example of an action the robot never tried.

The return uses the measured final distance **d** in millimeters, the largest neighbor drift **p** in millimeters over the whole trial including the shared prefix, and the total push count **n**. A pass needs d ≤ 10 and p ≤ 20.

```text
G = pass − 1[p > 20] − 0.50 min(d/50, 1) − 0.35 min(p/25, 1) − 0.03 n
```

Only the third command is under the learned policy's control in these branches. The later V132 actions supply the downstream consequence. This makes the update an offline contextual bandit with an observed return for each available action. The approach does not estimate a value for an arbitrary continuation policy.

## What the policy learns

A small softmax policy shifts the prior probabilities of 0.50, 0.25 and 0.25 for center, right and left. Each contact gets eight features. Four reverse sign under a mirror transformation, representing lateral goal error, the lever arm, nearby bodies and motion from the reset. The remaining four describe the bias, travel distance, friction estimate and absolute lateral error. Right and left share the same weights with opposite signs on the first four features.

The trainer maximizes the exact mean expected return within the recorded groups, with a KL penalty of 0.18 toward the prior and an L2 penalty of 0.018 on the weights. Every round performs 80 full-batch gradient steps with step size 0.7, continuing from the preceding weights and replaying earlier groups. Each family contributes new case slots 0–1, then 2–3, then 4. Slot 5 stays outside every gradient update and every support calculation. This split is by restored state, including all its branches. V133 prioritized historical disagreements, so even the held-out subset is a small development check.

## What changed during training

| Round | New states | Replayed states | Objective before | Objective after |
|---|---:|---:|---:|---:|
| 1 | 8 | 0 | -0.26508 | -0.18108 |
| 2 | 8 | 8 | 0.06788 | 0.07662 |
| 3 | 4 | 16 | 0.12760 | 0.13171 |

The objective includes the prior and weight penalties. Each row uses a different cumulative set. Compare before and after **within** the same row.

| Measured continuations | States | Shifted actions | Passes | Drift breaches | Mean return |
|---|---:|---:|---:|---:|---:|
| Fit · Center | 20 | 0 | 14 | 0 | 0.2409 |
| Fit · Policy | 20 | 0 | 14 | 0 | 0.2409 |
| Held out · Center | 4 | 0 | 2 | 1 | -0.2294 |
| Held out · Policy | 4 | 0 | 2 | 1 | -0.2294 |

The actor used 20 restored contexts for updates and reserved 4 complete groups for the final check. Its support radius was 1.137. The retention check **passed**. The actor retained the original endpoint in all held-out cases, so this check supplies no evidence of improvement. These returns come from selecting an already executed branch per state. A live controller still has to verify the contact and decide whether to use it.

## Why ask for a second choice?

Center was the most probable action on all 24 branch contexts. The learned weights raise its mass above both shifts. Before the independent benchmark, a check of the original modal proposal rule on the historical starts found no additions. We therefore kept the learned weights and held-out evaluation unchanged and made a separate proposal rule. The MPC already has the unmodified command. It may now consider one supported lateral alternative for that parent without having to issue it.

A diagnostic shows why a separate physical verifier matters. On these same restored contexts, always taking the supported side whenever available would change 13 of 20 fit commands and three of four held-out commands, before geometric filtering. That would give 13 fit passes and two held-out passes. The mean held-out return would be −0.2359, slightly below the center return. The four development groups informed the choice to test a proposer, so the held-out retention result cannot validate the proposal mechanism itself.

## From an actor score to a candidate contact

1. At push three, start from the inherited GPU shortlist and examine only target pushes. Do not propose extra shifts when measured neighbor displacement is already 18 mm or more.
2. Rank the two non-center alternatives by their probabilities. Require the directional probabilities to differ by at least 0.03 and a nearby training example in feature space. The support radius is the 95th percentile of leave-one-layout-out nearest distances with mirrored examples, clipped to [0.5, 2].
3. Rank possible additions using the inherited GPU score in mm minus twice the absolute difference between left and right probabilities. This affects only which alternatives are added. Reject duplicate commands, unsafe geometry and out-of-workspace endpoints. Keep at most three new options.
4. Preserve the original commands. The new options face the same nominal prediction, limited physical review slots, five material hypotheses, drift limits, angular risk, swept-volume veto and RGB-D check as other proposals. A generated endpoint can use a review slot that another contact would otherwise have received.

The policy gate compares modal actions on complete held-out groups against the center branches. Four complete groups are required, with at least as many passes, no additional breaches and no drop in mean return. The gate is separate from the independent physical benchmark. The probabilities describe action preferences. They do not estimate the probability of success.

## Reproduce

From the repository root, use the [analysis environment](../CONTRIBUTING.md). The default trainer recomputes the update and compares it with the stored weights and receipt.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m pivot_lab.branches
python -B -m unittest discover -s tests -p 'test_pivot_actor.py'
python -B -m pivot_lab.actor_train
```

Inspect the optional direction diagnostic with the recorded branch outcomes.

```python
from pivot_lab import actor, actor_train
from pose_lab.audit import read

data = read(actor.ROOT / "training.json")
for holdout in (False, True):
    rows = [r for r in data["groups"] if r["complete"] and (r["case"] == 5) == holdout]
    x, rewards = actor_train.arrays(rows)
    picks, _, _ = actor.choose(actor.load(), x, alternative=True)
    passes = sum(r["actions"][j]["success"] for r, j in zip(rows, picks))
    print(holdout, sum(picks != 0), passes, rewards[range(len(rows)), picks].mean())
```

Use `--publish` only in a clean copy where `reference/pivot/learning` does not yet exist. This writes the checkpoint and inputs, including the digests of every historical start and intervention.
