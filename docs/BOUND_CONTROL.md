# V81 and V84 · How far can Franka push without disturbing its neighbors?

[Study](BOUND_RESULTS.md) · [Interactive comparison](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#bound) · [Controller](../bound_lab/planner.py) · [Range model](../bound_lab/backward.py) · [Reproduce](BOUND_REPRODUCE.md)

On the previous [V80 range test](DRIVE_CONTROL.md#physical-range-test), the stroke with the greatest predicted advance exceeded a 20 mm neighbor displacement limit from eleven of twelve starting states. That limit applies at every physics tick, even if a neighbor later moves back. V81 estimates how far the target can travel under the constraint. V84 uses the estimate when choosing the preceding push.

## Screen a contact with a differentiable model

The controller reads three body poses and a scanned tile layout from RGB-D. For a candidate translational direction, it finds the first positive intersection of each target tile with each neighboring footprint. The local approximation uses disks of combined radius 28 mm. It ignores separating pairs. Fix the direction and let $s$ be predicted target motion, $a$ the first contact distance and $g=a-s$. We approximate unilateral contact with the positive root of

$$
\lambda(\lambda+g)=\epsilon^2, \qquad
\lambda=\tfrac12(\sqrt{g^2+4\epsilon^2}-g), \qquad
\frac{\partial\lambda}{\partial s}=\frac{\lambda}{\sqrt{g^2+4\epsilon^2}}.
$$

Here $\epsilon=1$ mm. The proxy splits the normal compression equally between two bodies. Its displacement variable has units of length. The actual dynamics verifier uses inferred material parameters. For the proxy, neighbor movement is monotone on a line, so its greatest distance from reset occurs at one endpoint. The online screen checks both endpoints against the **original reset**. This property does not hold for actual rotating, slipping bodies. The [physical evaluation](BOUND_RESULTS.md) checks every recorded sample.

For each of 35 direction and lever pairs, two parallel Gauss–Newton updates reduce the squared travel mismatch plus 24 times the squared positive drift excess above 16 mm. The active contact derivatives enter the diagonal system. The [gradient check](../tests/test_bound_travel.py) compares them with central differences. Two subsequent inversion iterations convert target motion to paddle travel using the frozen V77 law. We bracket this drive with two nearby lengths, screen the 105 proposals and forward at most 12. This local optimization differentiates the smooth contact proxy. It does not differentiate the discrete contact selector or Isaac Sim.

## Calibrate the risk of motion beyond 20 mm

A [ridge logistic model](../bound_lab/travel.py) learns from target strokes in the V72, V76 and V80 archives. Its ten coefficients use drive length, gap, offset, their interactions, predicted peak displacement, starting displacement and estimated material properties. The training label includes all physical ticks from reset through the end of the action. The first 22 layouts of each family contribute fitting data. The remaining five stay together in a development holdout. V84 uses new layouts and four unseen target shapes.

| Model on the same 134 development strokes | Fit strokes | Brier score ↓ | Breaches detected out of 11 | Compliant strokes rejected out of 123 |
|---|---:|---:|---:|---:|
| [Historical control](../reference/bound/travel/fit.json) | 663 | 0.0737 | 1 | 5 |
| [With the 48 V80 range trials](../reference/bound/travel/bound.json) | 711 | 0.0817 | 3 | 12 |

The second fit catches two additional breaches at the chosen 0.20 threshold. It also rejects seven additional compliant pushes and has a higher held-out Brier score. We froze this more conservative fit before V84 because the earlier panel exposed high drift on long commands. The threshold is a ranking and screening choice. It confers no safety guarantee.

## Back up from a potential finish

At decisions three and four, the planner takes each candidate's predicted first settled pose and checks **245 possible successors**. Seven directions and five offsets combine with seven drives. Five fixed drives are 12, 25, 44, 70 and 112 mm. Two adapt to the remaining error and the estimated first collision. A successor must pass paddle access checks with 6 mm descent margin, predicted peak drift at most 20 mm and estimated breach probability at most 0.20.

The largest projected displacement gives capacity. The nearest sampled endpoint or the existing position gives residual distance. An empty admissible set gives zero capacity. After push three, the heuristic subtracts half a projected reach for one additional action. There is no interpolation between sampled endpoints. The observer recomputes the estimate from the next camera frame, without changing the recorded decision. The paired comparison also applies V77 to exactly the same post-fourth predicted poses.

## V84 online control

The GPU screens candidates under five friction responses. The short list preserves multiple target directions and distinct neighbor moves. For first decisions with a multi-step search, the light, normal and deep tiers allow 14, 16 and 18 target slots. With one-step search the corresponding limits are 23, 26 and 30. Up to nine children survive the second level, then up to five per later level. Three or four finalists receive detailed verification for a one-step search. Limits are fixed before evaluation and do not prune wall-clock outliers from the results.

The inherited six-degree-of-freedom contact solver reviews each shortlisted trajectory under multiple hypotheses. V84 then applies the [angular prediction](BOUND_WORLD.md) and [long-term return scores](BOUND_LEARNING.md). We charge the change in terminal XY error, plus an orientation term. The latter is the largest shift of an edge 40 mm from the rotation axis between the nominal and corrected orientation. Its weight grows from 0.2 to 1 as the nearest center distance decreases from 130 to 70 mm. The edge cost caps at 9 mm. It is a caution term for large predicted corrections near other objects. It cannot establish which pose estimate is correct.

The ranking adds the constrained range estimate, upper-tail drift and approach risk, retaining the inherited feasibility veto. Only the first stroke is sent. The controller can request RGB-D feedback at 7.5 or 15 Hz. V46 remains the default. V84 runs as a frozen experimental arm without an automatic promotion step.

## Which action first crossed 20 mm?

The [first-crossing audit](../reference/bound/crossing.json) follows all 216 primary runs from the measured reset. It assigns each violation to the action and phase that produced the first sample over 20 mm. A sample taken immediately after a transition belongs to the step that just finished. Each episode contributes at most one event. The denominator at each push counts layouts still within the limit that executed that push.

| First crossing / still at risk | Probe | Push 2 | Push 3 | Push 4 | Push 5 |
|---|---:|---:|---:|---:|---:|
| V46 | 0/108 | 8/107 | 2/92 | 4/71 | 6/52 |
| V84 | 1/108 | **15/103** | 2/81 | 2/61 | 4/39 |

For V84, 18 first crossings occurred during the push and six during lift. Of 284 executed post-probe commands, 147 had a largest predicted first-action displacement below 15 mm across the verified hypotheses. Five of those 147 still exceeded 20 mm. **Fifteen of the 24 V84 breaches occurred on push two**, before the third- and fourth-push backward checks. This suggests testing an earlier screen and measuring its cost in missed placements.

| Mutually exclusive outcome | V46 | V84 |
|---|---:|---:|
| Pass | 46 | 36 |
| Breach at any time | 20 | 24 |
| Within drift limit, missed goal, planner stopped early | 6 | 21 |
| Within drift limit, missed goal after five pushes | 36 | 27 |

V84 had 15 more unsuccessful early stops while still within the drift limit. An earlier veto alone could increase that count. A next test should offer a shorter, independently verified alternative when rejecting a push. Different earlier choices change the states seen by each controller. These counts do not establish a causal effect of any single cost.

## Physical range test

The [range diagnostic](../bound_lab/sweep.py) starts with the first three eligible states per scene family after the third V84 push. Eligibility requires a fourth-step property estimate, more than 10 mm left to travel, multiple admissible lengths and four distinct commands. Selection uses the preceding scan and estimates. It does not require success, a fourth command or a successful risk prediction.

For each state, A is the farthest predicted advance over the geometric candidates. We include the candidate with the greatest predicted advance after screening when available, the lowest-risk candidate and the nearest predicted finish. Duplicate commands count once. We fill any remaining slots in ray order. If no candidate passes the screen, the policy abstains in this comparison. We still execute four open-loop interventions to test that forecast. These forced controls can violate the MPC constraints. Their results remain separate from paired success and latency.

Each trial restores the same body and joint state. The [audit](../reference/bound/sweep/results.json) verifies positions, orientations, velocities, motion records, property readbacks, scan hashes and the complete 240 Hz displacement trace including the archived prefix. Positive progress can include overshoot. Four physical observations give only a lower bound on achievable travel.

| Choice from the same 12 starts | Mean forward motion | Breaches |
|---|---:|---:|
| A · Most predicted advance before screening | 74.65 mm | 12/12 |
| B · Most predicted advance after screening | 26.62 mm | 5/12 |
| C · Lowest predicted risk | 7.04 mm | 0/12 |
| D · Fourth distinct alternative | 28.47 mm | 8/12 |

All 12 starts had at least one admissible command. All 12 changed their choice under screening. The screened command achieved the most compliant progress among the four measured choices on four starts. On the other eight, either a different action went farther within the limit or the screened action itself breached it. A 12 mm drive was the lowest-risk command on each start. The comparison is descriptive and limited to these eligible states. It does not estimate success rates under a different closed-loop policy.

[Explore the four strokes per start](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#dsweepPanel) · [Full measurement table](../reference/bound/sweep/results.json)

## Checkpoint interventions

The paired benchmark identified six next commands changed by substituting V78 for V82 and one changed by substituting V79 for V83. We selected **every disagreement**, regardless of outcome. The [schedule](../bound_lab/contrast.py) verifies the original command and that its alternative passed the same feasibility check. We restored the measured body poses and velocities, Franka joint positions and estimated velocities before each decision. Both branches ran one command **without visual servoing**. Execution order alternated across pairs. The two arms of this comparison include the same physical history through the restart. The [audit](../reference/bound/contrast/results.json) checks reset agreement, the commanded motion, recorded properties and the displacement limit over the entire trace.

| Layout · push | Checkpoints | Initial error (mm) | New error / peak drift (mm) | Prior error / peak drift (mm) |
|---|---|---:|---:|---:|
| Low 025 · 2 | V82 vs V78 | 112.21 | 24.44 / 18.17 | 34.25 / 10.58 |
| High 011 · 4 | V82 vs V78 | 27.54 | 2.81 / 14.80 | 4.05 / 13.98 |
| High 015 · 5 | V82 vs V78 | 27.05 | 18.46 / 15.91 | 18.58 / 15.81 |
| West 002 · 2 | V82 vs V78 | 99.44 | 3.50 / 6.51 | 11.74 / 26.21 |
| West 020 · 2 | V82 vs V78 | 113.57 | 60.82 / 6.10 | 35.42 / 10.56 |
| East 020 · 5 | V82 vs V78 | 46.04 | 27.28 / 16.08 | 26.66 / 17.09 |
| High 024 · 3 | V83 vs V79 | 11.49 | 1.58 / 17.84 | 2.52 / 17.49 |

V82's choice landed closer on four of six starts. On West 002, its push reached the goal while the older choice exceeded the neighbor limit. On West 020 the older choice finished 25.40 mm closer. Both return models passed the one-push test on High 024. These seven comparisons cover disagreements alone, with a single restart per action. They measure the immediate physical consequences of choosing a stroke. Neither the original visual correction nor the subsequent closed-loop decisions ran here. The results cannot establish an increase in full-task success.

[Explore the seven physical comparisons](https://lhappycureall.github.io/physical-ai-simulation-lab/bound.html#contrast84) · [Reproduce](BOUND_REPRODUCE.md#execute-both-sides-of-each-checkpoint-disagreement)
